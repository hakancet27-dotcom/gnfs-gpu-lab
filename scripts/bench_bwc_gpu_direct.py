#@title GNFS-GPU-Lab — Direct A100 bwc-gpu Verification & Real c133 Matrix A/B Benchmark
import os, pathlib, re, shutil, signal, subprocess, sys, tarfile, threading, time, traceback

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
CADO_LA_BUILD = CADO_DIR / "build" / "universal-la"
SIEVER = CADO_DIR / "gpu-siever"
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")

if not (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists():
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

for p in [*(SIEVER / "scripts").glob("*"), CADO_LA_BUILD / "linalg" / "bwc" / "bwc.pl"]:
    if p.exists():
        p.chmod(p.stat().st_mode | 0o755)

JOBS = os.cpu_count() or 8
os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = (
    f"{CADO_LA_BUILD}/utils:{CADO_LA_BUILD}/linalg/bwc:"
    f"{CADO_BUILD}/utils:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
)
os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
os.environ["OMPI_MCA_plm_rsh_agent"] = "false"
os.environ["BWC_LA_BUILD"] = str(CADO_LA_BUILD)
os.environ["BWC_MPI"] = "1x1"
os.environ["BWC_HOSTS"] = "localhost"
os.environ["SPMV_GF2_ADDMUL64"] = "nibble"
os.environ["PYTHONUNBUFFERED"] = "1"

# Create safe GPU launcher (mm_impl=cuda + krylov_prog=gkrylov + lingen_prog=lingen_b64 + mksol_prog=mksol)
SAFE_SH = pathlib.Path("/content/bwc-gpu-safe")
bwc_src = (SIEVER / "scripts" / "bwc-gpu").read_text(encoding="utf-8")
assert "lingen_prog=glingen" in bwc_src and "mksol_prog=gmksol" in bwc_src
SAFE_SH.write_text(
    bwc_src.replace("lingen_prog=glingen", "lingen_prog=lingen_b64").replace("mksol_prog=gmksol", "mksol_prog=mksol"),
    encoding="utf-8",
)
SAFE_SH.chmod(0o755)

INTERESTING_RE = re.compile(
    r"gkrylov|glingen|gmksol|lingen|mksol|krylov|secure|cleanup|Total|Checking|Warning|Error|Done|iteration|s/iter|sec/iter|solution|nullspace|spmv_gf2|cuda|stale|replica|abort|fail|assert",
    re.I,
)

def run_bwc(launcher: pathlib.Path, matrix: pathlib.Path, wdir: pathlib.Path, clean: bool, interval: str, timeout_s: int):
    if clean and wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(launcher),
        ":complete",
        f"matrix={matrix}",
        f"wdir={wdir}",
        "m=64",
        "n=64",
        "nullspace=left",
        "prime=2",
    ]
    env = os.environ.copy()
    env["BWC_INTERVAL"] = interval
    print(f"\n=== RUN {launcher.name} on {matrix.name} (wdir={wdir.name}, timeout={timeout_s}s) ===", flush=True)
    t0 = time.perf_counter()
    timed_out = threading.Event()
    lines = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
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
            if INTERESTING_RE.search(s):
                print(s, flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()

    wall_s = round(time.perf_counter() - t0, 2)
    if timed_out.is_set() or rc != 0:
        tag = "TIMEOUT" if timed_out.is_set() else f"FAILED(rc={rc})"
        print(f"[{launcher.name}] {tag} after {wall_s}s\n--- last 40 lines ---\n" + "\n".join(lines[-40:]), flush=True)
        return False, wall_s, lines
    return True, wall_s, lines

try:
    # Step A: Fast c60 direct bwc-gpu safe verification (~5s)
    c60_mat = pathlib.Path("/content/c60_bwc_smoke/c60.sparse.bin")
    assert c60_mat.exists(), f"Missing c60 matrix: {c60_mat}"
    ok60, w60, lines60 = run_bwc(
        SAFE_SH,
        c60_mat,
        pathlib.Path("/content/bwc_direct_c60"),
        clean=True,
        interval="100",
        timeout_s=90,
    )
    if ok60:
        sols60 = list(pathlib.Path("/content/bwc_direct_c60").glob("W*"))
        print(f"[C60 BWC-GPU SAFE] PASS | wall={w60}s | solutions={len(sols60)}", flush=True)
    else:
        print(f"[C60 BWC-GPU SAFE] FAILED after {w60}s — continuing to Step B (c133)!", flush=True)

    # Step B: Direct A/B on our exact c133 matrix (CPU baseline = 2,786.75 s / 46m 27s)
    c133_mat = pathlib.Path("/content/c133_run/c135.sparse.bin")
    if not c133_mat.exists():
        print(f"SKIP Step B: {c133_mat} not found on local runtime", flush=True)
    else:
        wdir133 = pathlib.Path("/content/bwc_direct_c133")
        ok133, total_bwc_s, lines133 = run_bwc(
            SAFE_SH,
            c133_mat,
            wdir133,
            clean=True,
            interval="1024",
            timeout_s=900,
        )
        txt133 = "\n".join(lines133)
        t_kry = re.search(r"Timings for gkrylov:\s*\(wct\)\s*([\d.]+)", txt133)
        t_lin = re.search(r"Timings for lingen_b64:\s*\(wct\)\s*([\d.]+)", txt133)
        t_mks = re.search(r"Timings for mksol:\s*\(wct\)\s*([\d.]+)", txt133)
        print(
            f"[C133 STAGES] ok={ok133} | wall={total_bwc_s}s | "
            f"gkrylov={t_kry.group(1) if t_kry else '?'}s | "
            f"lingen_b64={t_lin.group(1) if t_lin else '?'}s | "
            f"mksol={t_mks.group(1) if t_mks else '?'}s",
            flush=True,
        )
        if ok133:
            cpu_base = 2786.75
            speedup = round(cpu_base / total_bwc_s, 2)
            sols133 = list(wdir133.glob("W*"))
            print(
                f"\n=== C133_BWC_GPU_BENCH_PASS ===\n"
                f"mode=SAFE GPU (mm_impl=cuda, nibble, gkrylov + lingen_b64 + mksol)\n"
                f"A100_bwc_wall={total_bwc_s}s ({round(total_bwc_s/60, 2)} min) | "
                f"12vCPU_baseline={cpu_base}s (46.45 min) | speedup={speedup}x | solutions={len(sols133)}",
                flush=True,
            )
except Exception:
    print("SCRIPT_EXCEPTION:\n" + traceback.format_exc(), flush=True)
