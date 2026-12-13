#@title Target #2: Factor 331#/5 - 1 (c133, FactorDB 1100000000001535440) on A100
import json, math, os, pathlib, re, shutil, subprocess, sys, tarfile, threading, time

TARGET_NAME = "331#/5 - 1 (c133)"
FACTORDB_ID = "1100000000001535440"
N = "1281723795614394493421808338595475589472283821952237521038240911821033818884509381256217913593131660328018583686649613506827278448933"

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
SIEVER = CADO_DIR / "gpu-siever"
DRIVE_CACHE = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache/gnfs_bin_universal.tar.gz")

WORKDIR = pathlib.Path("/content/c133_run")
DRIVE_BACKUP = pathlib.Path("/content/drive/MyDrive/gnfs_runs/c133_331primorial_m1")

# Ensure universal binaries exist (extract from Drive cache if fresh runtime)
if not (SIEVER / "glas-gpu-opt").exists():
    from google.colab import drive
    if not pathlib.Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
    assert DRIVE_CACHE.exists(), f"Missing universal cache archive: {DRIVE_CACHE}"
    UNI_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {DRIVE_CACHE} -> {UNI_ROOT} ...", flush=True)
    with tarfile.open(DRIVE_CACHE, "r:gz") as tf:
        tf.extractall(UNI_ROOT)

for p in [
    SIEVER / "glas-gpu",
    SIEVER / "glas-gpu-opt",
    SIEVER / "gpu-ropt",
    SIEVER / "gps1",
    SIEVER / "eprime",
    CADO_BUILD / "cado-nfs.py",
    *(SIEVER / "scripts").glob("*"),
]:
    if p.exists():
        p.chmod(p.stat().st_mode | 0o755)

JOBS = os.cpu_count() or 8
os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = (
    f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64:"
    f"{os.environ.get('LD_LIBRARY_PATH', '')}"
)
os.environ["GPS1_BIN"] = str(SIEVER / "gps1")
os.environ["GLAS_BIN"] = str(SIEVER / "glas-gpu-opt")
os.environ["GLAS_SKIP_BOUND"] = "2"
os.environ["GLAS_GPU_STATS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

WORKDIR.mkdir(parents=True, exist_ok=True)
log_path = WORKDIR / "run.log"

def checkpoint_to_drive():
    try:
        if not pathlib.Path("/content/drive/MyDrive").exists():
            return
        DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
        for pat in ("run.log", "*.poly", "*.parameters_snapshot.*", "*.db"):
            for src in WORKDIR.glob(pat):
                if src.is_file():
                    shutil.copy2(src, DRIVE_BACKUP / src.name)
        for up_dir in WORKDIR.glob("*.upload"):
            if up_dir.is_dir():
                dst_up = DRIVE_BACKUP / up_dir.name
                dst_up.mkdir(parents=True, exist_ok=True)
                for gz in up_dir.glob("*.gz"):
                    dst_gz = dst_up / gz.name
                    if not dst_gz.exists() or dst_gz.stat().st_size != gz.stat().st_size:
                        shutil.copy2(gz, dst_gz)
    except Exception as exc:
        print(f"[checkpoint warning] {exc}", flush=True)

stop_ckpt = threading.Event()

def ckpt_loop():
    while not stop_ckpt.wait(180):
        checkpoint_to_drive()

snaps = sorted(WORKDIR.glob("*.parameters_snapshot.*"), key=lambda p: p.stat().st_mtime, reverse=True)
cado_py = CADO_BUILD / "cado-nfs.py"
assert cado_py.exists(), f"Missing {cado_py}"

if snaps:
    print(f"Resuming {TARGET_NAME} from snapshot: {snaps[0].name}", flush=True)
    cmd = [sys.executable, "-u", str(cado_py), str(snaps[0])]
else:
    print(f"Starting {TARGET_NAME} (digits={len(N)}, FactorDB={FACTORDB_ID}) on {JOBS} threads + GLAS_BIN=glas-gpu-opt (SB=2), qrange=40000", flush=True)
    cmd = [
        sys.executable, "-u", str(cado_py),
        N,
        f"tasks.workdir={WORKDIR}",
        f"tasks.execpath={CADO_BUILD}",
        f"tasks.polyselect.polyselect.execpath={SIEVER}/scripts",
        "tasks.polyselect.polyselect.execbin=polyselect-gps1",
        f"tasks.polyselect.polyselect_ropt.execpath={SIEVER}",
        "tasks.polyselect.polyselect_ropt.execbin=gpu-ropt",
        f"tasks.sieve.las.execpath={SIEVER}/scripts",
        "tasks.sieve.las.execbin=las-glas",
        "tasks.sieve.adjust_strategy=0",
        "tasks.sieve.qrange=40000",
        "slaves.hostnames=localhost",
        "slaves.nrclients=1",
        "--client-threads", str(JOBS),
        "--server-threads", str(JOBS),
    ]

PROGRESS_RE = re.compile(
    r"Info:Complete|Starting|ETA|Found|krylov|lingen|mksol|Total cpu/elapsed|Error|Traceback|Warning|Polynomial Selection"
)

t0 = time.perf_counter()
ckpt_thread = threading.Thread(target=ckpt_loop, daemon=True)
ckpt_thread.start()

last_nonempty = ""
rc = -1
try:
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {time.strftime('%Y-%m-%d %H:%M:%S')} cmd={' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            s = line.rstrip("\r\n")
            if s.strip():
                last_nonempty = s.strip()
            if PROGRESS_RE.search(s):
                print(s, flush=True)
        rc = proc.wait()
finally:
    stop_ckpt.set()
    checkpoint_to_drive()

wall_s = round(time.perf_counter() - t0, 2)
if rc != 0:
    tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    raise RuntimeError(f"cado-nfs.py failed (rc={rc}) after {wall_s}s.\n--- run.log tail ---\n{tail}")

def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True

factors_str = last_nonempty.split()
factors_int = [int(x) for x in factors_str]
prod_ok = math.prod(factors_int) == int(N)
primes_ok = all(is_probable_prime(x) for x in factors_int)
assert prod_ok and primes_ok, f"Verification failed: factors={factors_str} prod_ok={prod_ok} primes_ok={primes_ok}"

log_txt = log_path.read_text(encoding="utf-8", errors="replace")
m_tot = re.search(r"Total cpu/elapsed time for entire Complete Factorization\s+([\d.]+)/([\d.]+)", log_txt)
result = {
    "target": TARGET_NAME,
    "factordb_id": FACTORDB_ID,
    "N": N,
    "digits": len(N),
    "pipeline": "gps1 + gpu-ropt + las-glas (glas-gpu-opt, GLAS_SKIP_BOUND=2, qrange=40000, adjust_strategy=0)",
    "wall_s": wall_s,
    "cado_cpu_s": float(m_tot.group(1)) if m_tot else None,
    "cado_elapsed_s": float(m_tot.group(2)) if m_tot else None,
    "factors": factors_str,
    "factor_digits": [len(x) for x in factors_str],
    "product_match": prod_ok,
    "all_prime": primes_ok,
}

(WORKDIR / "FACTORS.txt").write_text(" ".join(factors_str) + "\n", encoding="utf-8")
(WORKDIR / "c133_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
if pathlib.Path("/content/drive/MyDrive").exists():
    DRIVE_BACKUP.mkdir(parents=True, exist_ok=True)
    shutil.copy2(WORKDIR / "FACTORS.txt", DRIVE_BACKUP / "FACTORS.txt")
    shutil.copy2(WORKDIR / "c133_result.json", DRIVE_BACKUP / "c133_result.json")
    shutil.copy2(log_path, DRIVE_BACKUP / "run.log")

print("=== C133_FACTORED_OK ===", flush=True)
print(json.dumps(result, indent=2), flush=True)
