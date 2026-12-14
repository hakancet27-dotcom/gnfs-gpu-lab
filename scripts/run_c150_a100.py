#@title GNFS-GPU-Lab — Full GPU C140/C150 Runner on Colab A100 (gps1 + gpu-ropt + glas-gpu-opt + patched bwc-gpu + Drive Resume)
import json, math, os, pathlib, re, shutil, subprocess, sys, tarfile, threading, time, traceback

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
CADO_LA_BUILD = CADO_DIR / "build" / "universal-la"
SIEVER = CADO_DIR / "gpu-siever"
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")
MAIN_CACHE = DRIVE_CACHE_DIR / "gnfs_bin_universal.tar.gz"
BWC_CACHE = DRIVE_CACHE_DIR / "gnfs_bwc_universal.tar.gz"

PROGRESS_RE = re.compile(
    r"Info:Complete|Starting|ETA|Found|krylov|gkrylov|lingen|glingen|mksol|gmksol|Total cpu/elapsed|Error|Traceback|Warning|Polynomial Selection|spmv_gf2",
    re.I,
)


def sh(cmd):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {cmd}")


def ensure_runtime():
    if shutil.which("mpirun") is None:
        sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openmpi-bin")

    need_main = not (SIEVER / "glas-gpu-opt").exists()
    need_bwc = not (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists() or not (SIEVER / "scripts" / "bwc-gpu").exists()
    if need_main or need_bwc:
        from google.colab import drive
        if not pathlib.Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        UNI_ROOT.mkdir(parents=True, exist_ok=True)
        if need_main:
            assert MAIN_CACHE.exists(), f"Missing universal cache archive: {MAIN_CACHE}"
            print(f"Extracting {MAIN_CACHE} -> {UNI_ROOT} ...", flush=True)
            with tarfile.open(MAIN_CACHE, "r:gz") as tf:
                tf.extractall(UNI_ROOT)
        if need_bwc:
            assert BWC_CACHE.exists(), f"Missing universal bwc-gpu archive: {BWC_CACHE}"
            print(f"Extracting {BWC_CACHE} -> {UNI_ROOT} ...", flush=True)
            with tarfile.open(BWC_CACHE, "r:gz") as tf:
                tf.extractall(UNI_ROOT)

    bwc_gpu_sh = SIEVER / "scripts" / "bwc-gpu"
    bwc_txt = bwc_gpu_sh.read_text(encoding="utf-8")
    assert "BWC_LINGEN_PROG" in bwc_txt, (
        "Detected unpatched bwc-gpu cache. Run build_bwc_universal_colab.py first "
        "to rebuild libmatmul_b*_cuda.so with the single-GPU spmv_gf2.cu fix and update Drive cache."
    )

    for p in [
        SIEVER / "glas-gpu",
        SIEVER / "glas-gpu-opt",
        SIEVER / "gpu-ropt",
        SIEVER / "gps1",
        SIEVER / "eprime",
        CADO_BUILD / "cado-nfs.py",
        CADO_LA_BUILD / "linalg" / "bwc" / "bwc.pl",
        *(SIEVER / "scripts").glob("*"),
    ]:
        if p.exists():
            p.chmod(p.stat().st_mode | 0o755)


def sync_tree_incremental(src_dir: pathlib.Path, dst_dir: pathlib.Path):
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in src_dir.iterdir():
        if src.is_dir():
            sync_tree_incremental(src, dst_dir / src.name)
        elif src.is_file():
            dst = dst_dir / src.name
            if (not dst.exists()) or dst.stat().st_size != src.stat().st_size or int(src.stat().st_mtime) > int(dst.stat().st_mtime):
                shutil.copy2(src, dst)


def restore_from_drive(workdir: pathlib.Path, drive_backup: pathlib.Path):
    if list(workdir.glob("*.parameters_snapshot.*")) or not drive_backup.exists():
        return
    snaps = list(drive_backup.glob("*.parameters_snapshot.*"))
    if not snaps:
        return
    print(f"Restoring previous checkpoint from {drive_backup} -> {workdir} ...", flush=True)
    for pat in ("run.log", "*.poly", "*.parameters_snapshot.*", "*.db", "*.roots*"):
        for src in drive_backup.glob(pat):
            if src.is_file():
                shutil.copy2(src, workdir / src.name)
    for sub in list(drive_backup.glob("*.upload")) + list(drive_backup.glob("*.bwc")):
        if sub.is_dir():
            sync_tree_incremental(sub, workdir / sub.name)


def checkpoint_to_drive(workdir: pathlib.Path, drive_backup: pathlib.Path):
    try:
        if not pathlib.Path("/content/drive/MyDrive").exists():
            return
        drive_backup.mkdir(parents=True, exist_ok=True)
        for pat in ("run.log", "*.poly", "*.parameters_snapshot.*", "*.db", "*.roots*"):
            for src in workdir.glob(pat):
                if src.is_file():
                    shutil.copy2(src, drive_backup / src.name)
        for sub in list(workdir.glob("*.upload")) + list(workdir.glob("*.bwc")):
            if sub.is_dir():
                sync_tree_incremental(sub, drive_backup / sub.name)
    except Exception as exc:
        print(f"[checkpoint warning] {exc}", flush=True)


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
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def default_tuning_for_digits(digits: int) -> dict:
    """Return digit-aware pipeline defaults that protect c240-c260+ from regressions."""
    if 135 <= digits <= 165:
        poly_adrange = "5040"
    elif 166 <= digits <= 172:
        poly_adrange = "15120"
    elif 173 <= digits <= 235:
        poly_adrange = "30000"
    else:
        poly_adrange = ""

    return {
        "filter_nslices_log": "4" if digits >= 200 else "3",
        "qrange": "250000" if digits >= 130 else "60000",
        "poly_adrange": poly_adrange,
        "poly_nrkeep": "36" if 140 <= digits <= 175 else "",
        "gpu_chunk_max": "28" if 180 <= digits <= 235 else "",
    }


def main():
    N = os.environ.get("TARGET_N", "").strip()
    if not N and len(sys.argv) > 1:
        N = sys.argv[1].strip()
    if not N or not N.isdigit():
        raise ValueError("Set TARGET_N=<decimal integer> (or pass N as argv[1]) before running run_c150_a100.py")

    digits = len(N)
    defaults = default_tuning_for_digits(digits)
    target_name = os.environ.get("TARGET_NAME", f"c{digits}")
    factordb_id = os.environ.get("FACTORDB_ID", "pending")
    run_slug = os.environ.get("RUN_SLUG", f"c{digits}_{factordb_id}")
    qrange = os.environ.get("QRANGE", defaults["qrange"])
    filter_nslices_log = os.environ.get("FILTER_NSLICES_LOG", defaults["filter_nslices_log"])
    skip_bound = os.environ.get("GLAS_SKIP_BOUND", "2")
    side0_cap_scale = os.environ.get("GLAS_SIDE0_CAP_SCALE", "0.25")
    poly_admax = os.environ.get("POLY_ADMAX", "").strip()
    poly_adrange = os.environ.get("POLY_ADRANGE", defaults["poly_adrange"]).strip()
    poly_nrkeep = os.environ.get("POLY_NRKEEP", defaults["poly_nrkeep"]).strip()
    gpu_chunk_max = os.environ.get("GLAS_GPU_CHUNK_MAX", defaults["gpu_chunk_max"]).strip()
    sieve_qmin = os.environ.get("SIEVE_QMIN", "").strip()
    # Default to lingen_b64 on 12-vCPU Colab: glingen spin-looped on single-GPU c150 (L=94208),
    # while gkrylov + patched single-GPU gmksol run cleanly on GPU.
    bwc_lingen_prog = os.environ.get("BWC_LINGEN_PROG", "lingen_b64")
    bwc_lingen_thr = os.environ.get("BWC_LINGEN_THR", "3x4")
    bwc_interval = os.environ.get("BWC_INTERVAL", "1024")
    ckpt_sec = int(os.environ.get("DRIVE_CKPT_SEC", "300"))

    workdir = pathlib.Path(os.environ.get("WORKDIR", f"/content/{run_slug}_run"))
    drive_backup = pathlib.Path(f"/content/drive/MyDrive/gnfs_runs/{run_slug}")

    ensure_runtime()

    jobs = os.cpu_count() or 8
    os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
    os.environ["LD_LIBRARY_PATH"] = (
        f"{CADO_LA_BUILD}/utils:{CADO_LA_BUILD}/linalg/bwc:"
        f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64:"
        f"{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    os.environ["GPS1_BIN"] = str(SIEVER / "gps1")
    os.environ["GLAS_BIN"] = str(SIEVER / "glas-gpu-opt")
    os.environ["GLAS_SKIP_BOUND"] = skip_bound
    os.environ["GLAS_SIDE0_CAP_SCALE"] = side0_cap_scale
    os.environ["GLAS_GPU_STATS"] = "1"
    if gpu_chunk_max:
        os.environ["GLAS_GPU_CHUNK_MAX"] = gpu_chunk_max
    if "GLAS_FLT_HOST_MR" in os.environ:
        os.environ["GLAS_FLT_HOST_MR"] = os.environ["GLAS_FLT_HOST_MR"]
    os.environ["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    os.environ["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    os.environ["OMPI_MCA_plm_rsh_agent"] = "false"
    os.environ["BWC_LA_BUILD"] = str(CADO_LA_BUILD)
    os.environ["BWC_MPI"] = "1x1"
    os.environ["BWC_HOSTS"] = "localhost"
    os.environ["BWC_INTERVAL"] = bwc_interval
    os.environ["BWC_LINGEN_PROG"] = bwc_lingen_prog
    os.environ["BWC_LINGEN_THR"] = bwc_lingen_thr
    os.environ["SPMV_GF2_NGPU"] = "1"
    os.environ["SPMV_GF2_ADDMUL64"] = "nibble"
    os.environ["PYTHONUNBUFFERED"] = "1"

    workdir.mkdir(parents=True, exist_ok=True)
    if not pathlib.Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    restore_from_drive(workdir, drive_backup)

    log_path = workdir / "run.log"
    snaps = sorted(workdir.glob("*.parameters_snapshot.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    cado_py = CADO_BUILD / "cado-nfs.py"
    assert cado_py.exists(), f"Missing {cado_py}"

    if snaps:
        print(f"Resuming {target_name} (c{digits}) from snapshot: {snaps[0].name}", flush=True)
        cmd = [sys.executable, "-u", str(cado_py), str(snaps[0])]
    else:
        print(
            f"Starting {target_name} (digits={digits}, FactorDB={factordb_id}) | "
            f"threads={jobs}, GLAS_BIN=glas-gpu-opt (SB={skip_bound}, S0_SCALE={side0_cap_scale}, "
            f"chunk_max={gpu_chunk_max or 'default'}), qrange={qrange}, nslices_log={filter_nslices_log}, "
            f"poly(adrange={poly_adrange or 'default'}, nrkeep={poly_nrkeep or 'default'}), "
            f"bwc-gpu (lingen={bwc_lingen_prog}, lingen_thr={bwc_lingen_thr})",
            flush=True,
        )
        cmd = [
            sys.executable, "-u", str(cado_py),
            N,
            f"tasks.workdir={workdir}",
            f"tasks.execpath={CADO_BUILD}",
            f"tasks.polyselect.polyselect.execpath={SIEVER}/scripts",
            "tasks.polyselect.polyselect.execbin=polyselect-gps1",
            f"tasks.polyselect.polyselect_ropt.execpath={SIEVER}",
            "tasks.polyselect.polyselect_ropt.execbin=gpu-ropt",
            f"tasks.sieve.las.execpath={SIEVER}/scripts",
            "tasks.sieve.las.execbin=las-glas",
            "tasks.sieve.adjust_strategy=0",
            f"tasks.sieve.qrange={qrange}",
            f"tasks.filter.nslices_log={filter_nslices_log}",
            f"tasks.linalg.bwc.execpath={SIEVER}/scripts",
            "tasks.linalg.bwc.execbin=bwc-gpu",
            "slaves.hostnames=localhost",
            "slaves.nrclients=1",
            "--client-threads", str(jobs),
            "--server-threads", str(jobs),
        ]
        if poly_admax:
            cmd.insert(-4, f"tasks.polyselect.admax={poly_admax}")
        if poly_adrange:
            cmd.insert(-4, f"tasks.polyselect.adrange={poly_adrange}")
        if poly_nrkeep:
            cmd.insert(-4, f"tasks.polyselect.nrkeep={poly_nrkeep}")
        if sieve_qmin:
            cmd.insert(-4, f"tasks.sieve.qmin={sieve_qmin}")

    stop_ckpt = threading.Event()

    def ckpt_loop():
        while not stop_ckpt.wait(ckpt_sec):
            checkpoint_to_drive(workdir, drive_backup)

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
        checkpoint_to_drive(workdir, drive_backup)

    wall_s = round(time.perf_counter() - t0, 2)
    if rc != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"cado-nfs.py failed (rc={rc}) after {wall_s}s.\n--- run.log tail ---\n{tail}")

    factors_str = last_nonempty.split()
    factors_int = [int(x) for x in factors_str]
    prod_ok = math.prod(factors_int) == int(N)
    primes_ok = all(is_probable_prime(x) for x in factors_int)
    assert prod_ok and primes_ok, f"Verification failed: factors={factors_str} prod_ok={prod_ok} primes_ok={primes_ok}"

    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    m_tot = re.search(r"Total cpu/elapsed time for entire Complete Factorization\s+([\d.]+)/([\d.]+)", log_txt)
    result = {
        "target": target_name,
        "factordb_id": factordb_id,
        "N": N,
        "digits": digits,
        "pipeline": (
            f"gps1 (adrange={poly_adrange or 'default'}) + gpu-ropt (nrkeep={poly_nrkeep or 'default'}) "
            f"+ las-glas (glas-gpu-opt, GLAS_SKIP_BOUND={skip_bound}, "
            f"GLAS_SIDE0_CAP_SCALE={side0_cap_scale}, chunk_max={gpu_chunk_max or 'default'}, qrange={qrange}) "
            f"+ filter(nslices_log={filter_nslices_log}) + bwc-gpu (lingen={bwc_lingen_prog})"
        ),
        "wall_s": wall_s,
        "cado_cpu_s": float(m_tot.group(1)) if m_tot else None,
        "cado_elapsed_s": float(m_tot.group(2)) if m_tot else None,
        "factors": factors_str,
        "factor_digits": [len(x) for x in factors_str],
        "product_match": prod_ok,
        "all_prime": primes_ok,
    }

    (workdir / "FACTORS.txt").write_text(" ".join(factors_str) + "\n", encoding="utf-8")
    (workdir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if pathlib.Path("/content/drive/MyDrive").exists():
        drive_backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(workdir / "FACTORS.txt", drive_backup / "FACTORS.txt")
        shutil.copy2(workdir / "result.json", drive_backup / "result.json")
        shutil.copy2(log_path, drive_backup / "run.log")

    print(f"=== C{digits}_FACTORED_OK ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SCRIPT_EXCEPTION: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
