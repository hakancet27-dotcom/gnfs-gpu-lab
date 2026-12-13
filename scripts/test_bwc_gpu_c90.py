#@title GNFS-GPU-Lab — Live A100 End-to-End c90 Test for bwc-gpu (gkrylov + glingen + gmksol)
import os, pathlib, re, shutil, signal, subprocess, sys, tarfile, threading, time, traceback

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
CADO_LA_BUILD = CADO_DIR / "build" / "universal-la"
SIEVER = CADO_DIR / "gpu-siever"
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")

if not (CADO_BUILD / "cado-nfs.py").exists() or not (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists():
    from google.colab import drive
    if not pathlib.Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    UNI_ROOT.mkdir(parents=True, exist_ok=True)
    for pkg in ("gnfs_bin_universal.tar.gz", "gnfs_bwc_universal.tar.gz"):
        arc = DRIVE_CACHE_DIR / pkg
        assert arc.exists(), f"Missing Drive cache: {arc}"
        print(f"Extracting {arc} -> {UNI_ROOT} ...", flush=True)
        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(UNI_ROOT)

for p in [
    SIEVER / "gps1",
    SIEVER / "glas-gpu",
    SIEVER / "glas-gpu-opt",
    SIEVER / "gpu-ropt",
    SIEVER / "eprime",
    *(SIEVER / "scripts").glob("*"),
    CADO_BUILD / "cado-nfs.py",
    CADO_LA_BUILD / "linalg" / "bwc" / "bwc.pl",
]:
    if p.exists():
        p.chmod(p.stat().st_mode | 0o755)

JOBS = os.cpu_count() or 8
os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = (
    f"{CADO_LA_BUILD}/utils:{CADO_LA_BUILD}/linalg/bwc:"
    f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64:"
    f"{os.environ.get('LD_LIBRARY_PATH', '')}"
)
os.environ["GPS1_BIN"] = str(SIEVER / "gps1")
os.environ["GLAS_BIN"] = str(SIEVER / "glas-gpu-opt")
os.environ["GLAS_SKIP_BOUND"] = "2"
os.environ["GLAS_GPU_STATS"] = "1"
os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
os.environ["OMPI_MCA_plm_rsh_agent"] = "false"
os.environ["BWC_LA_BUILD"] = str(CADO_LA_BUILD)
os.environ["BWC_MPI"] = "1x1"
os.environ["BWC_HOSTS"] = "localhost"
os.environ["PYTHONUNBUFFERED"] = "1"

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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

p0 = next_prime(35 * 10**43 + 17)
q0 = next_prime(41 * 10**43 + 109)
N = str(p0 * q0)
assert len(N) == 90, f"Unexpected digit length: {len(N)}"

PROGRESS_RE = re.compile(
    r"Starting|ETA|gkrylov|glingen|gmksol|lingen|mksol|Total cpu/real|Total cpu/elapsed|Error|Traceback|Linear Algebra"
)

def run_c90(label: str, workdir: pathlib.Path, execpath: pathlib.Path, execbin: str, timeout_s: int = 240):
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(CADO_BUILD / "cado-nfs.py"),
        N,
        f"tasks.workdir={workdir}",
        f"tasks.execpath={CADO_BUILD}",
        "tasks.I=12",
        f"tasks.sieve.las.execpath={SIEVER}/scripts",
        "tasks.sieve.las.execbin=las-glas",
        "tasks.sieve.adjust_strategy=0",
        f"tasks.linalg.bwc.execpath={execpath}",
        f"tasks.linalg.bwc.execbin={execbin}",
        "slaves.hostnames=localhost",
        "slaves.nrclients=1",
        "--client-threads", str(JOBS),
        "--server-threads", str(JOBS),
    ]
    print(f"\n=== RUNNING {label} (c90, timeout={timeout_s}s) ===", flush=True)
    t0 = time.perf_counter()
    timed_out = threading.Event()
    lines = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
        start_new_session=True,
    )

    def kill_on_timeout():
        timed_out.set()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(2)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(timeout_s, kill_on_timeout)
    timer.start()
    try:
        for ln in proc.stdout:
            s = ln.rstrip("\r\n")
            lines.append(s)
            if PROGRESS_RE.search(s) or (len(lines) > 5 and re.fullmatch(r"\d+(\s+\d+)+", s.strip())):
                print(s, flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()

    wall_s = round(time.perf_counter() - t0, 2)
    full_txt = "\n".join(lines)
    if timed_out.is_set() or rc != 0:
        status = "TIMEOUT" if timed_out.is_set() else f"FAILED(rc={rc})"
        print(f"\n[{label}] {status} after {wall_s}s", flush=True)
        print("--- cado stdout tail (last 25) ---\n" + "\n".join(lines[-25:]), flush=True)
        for f in sorted(workdir.glob("c90.bwc.*")):
            if f.is_file() and (f.suffix in (".1", ".log", ".stdout", ".stderr") or "bwc.std" in f.name):
                tail = f.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                print(f"--- {f.name} (last 25) ---\n" + "\n".join(tail), flush=True)
        return False, wall_s

    last_line = next((x.strip() for x in reversed(lines) if x.strip()), "")
    got_facs = set(int(x) for x in last_line.split())
    assert got_facs == {p0, q0}, f"Factor mismatch: {got_facs} != {{p0, q0}}"
    m_bwc = re.search(r"Linear Algebra: Total cpu/real time for bwc:\s*([\d.]+)/([\d.]+)", full_txt)
    m_tot = re.search(r"Total cpu/elapsed time for entire Complete Factorization\s+([\d.]+)/([\d.]+)", full_txt)
    print(
        f"\n=== C90_BWC_GPU_PASS ({label}) ===\n"
        f"wall={wall_s}s | cado_elapsed={m_tot.group(2) if m_tot else '?'}s | "
        f"bwc_real={m_bwc.group(2) if m_bwc else '?'}s | bwc_cpu={m_bwc.group(1) if m_bwc else '?'}s | "
        f"factors=({len(str(p0))}d x {len(str(q0))}d) VERIFIED",
        flush=True,
    )
    return True, wall_s

try:
    ok, _ = run_c90(
        "FULL bwc-gpu (gkrylov + glingen + gmksol)",
        pathlib.Path("/content/c90_bwc_test"),
        SIEVER / "scripts",
        "bwc-gpu",
        timeout_s=240,
    )

    if not ok:
        hybrid_sh = pathlib.Path("/content/bwc-gpu-hybrid")
        src_txt = (SIEVER / "scripts" / "bwc-gpu").read_text(encoding="utf-8")
        assert "lingen_prog=glingen" in src_txt
        hybrid_sh.write_text(src_txt.replace("lingen_prog=glingen", "lingen_prog=lingen_b64"), encoding="utf-8")
        hybrid_sh.chmod(0o755)
        ok_hyb, _ = run_c90(
            "HYBRID bwc-gpu (gkrylov + lingen_b64 + gmksol)",
            pathlib.Path("/content/c90_bwc_hybrid"),
            pathlib.Path("/content"),
            "bwc-gpu-hybrid",
            timeout_s=240,
        )
        if not ok_hyb:
            print("SCRIPT_FAILED: Both full bwc-gpu and hybrid gkrylov+lingen_b64+gmksol failed on c90", flush=True)
except Exception:
    print("SCRIPT_EXCEPTION:\n" + traceback.format_exc(), flush=True)
