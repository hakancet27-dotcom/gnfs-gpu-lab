"""Background job orchestration for GNFS GPU Lab (WSL process isolation)."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .wsl_bridge import WSL_DISTRO, WSL_USER

JOBS_STATE_PATH = Path(__file__).resolve().parent.parent / "jobs_history.json"


@dataclass
class JobRecord:
    job_id: str
    kind: str
    title: str
    params: Dict[str, Any]
    uses_gpu: bool
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    returncode: Optional[int] = None
    wsl_pgid: Optional[int] = None
    result: Optional[Dict[str, Any]] = None
    logs: List[str] = field(default_factory=list)
    _proc: Optional[subprocess.Popen] = field(default=None, repr=False, compare=False)
    _cancelled: bool = field(default=False, repr=False, compare=False)

    def to_dict(self, include_logs: bool = False) -> Dict[str, Any]:
        elapsed = None
        if self.started_at:
            end = self.finished_at or time.time()
            elapsed = round(end - self.started_at, 2)
        d = {
            "job_id": self.job_id,
            "kind": self.kind,
            "title": self.title,
            "params": self.params,
            "uses_gpu": self.uses_gpu,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": elapsed,
            "returncode": self.returncode,
            "result": self.result,
            "log_lines": len(self.logs),
        }
        if include_logs:
            d["logs"] = self.logs[-300:]
        return d


class JobManager:
    """Manages WSL background jobs with a single-GPU exclusion guard."""

    def __init__(self):
        self._lock = threading.Lock()
        self._gpu_busy_id: Optional[str] = None
        self._jobs: Dict[str, JobRecord] = {}
        self._load_history()

    def _load_history(self):
        if not JOBS_STATE_PATH.exists():
            return
        try:
            data = json.loads(JOBS_STATE_PATH.read_text(encoding="utf-8"))
            for item in data[-25:]:
                rec = JobRecord(
                    job_id=item["job_id"],
                    kind=item["kind"],
                    title=item["title"],
                    params=item.get("params", {}),
                    uses_gpu=item.get("uses_gpu", False),
                    status=("failed" if item.get("status") in ("running", "queued") else item.get("status", "completed")),
                    created_at=item.get("created_at", time.time()),
                    started_at=item.get("started_at"),
                    finished_at=item.get("finished_at"),
                    returncode=item.get("returncode"),
                    result=item.get("result"),
                    logs=item.get("logs", [])[-200:],
                )
                self._jobs[rec.job_id] = rec
        except Exception:
            pass

    def _save_history(self):
        try:
            snap = [j.to_dict(include_logs=True) for j in list(self._jobs.values())[-25:]]
            JOBS_STATE_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        except Exception:
            pass

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict(include_logs=False) for j in items[:30]]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.to_dict(include_logs=True) if j else None

    def active_gpu_job(self) -> Optional[str]:
        with self._lock:
            if self._gpu_busy_id:
                j = self._jobs.get(self._gpu_busy_id)
                if j and j.status in ("running", "queued"):
                    return self._gpu_busy_id
                self._gpu_busy_id = None
            return None

    def start_job(self, kind: str, title: str, params: Dict[str, Any], wsl_script: str, uses_gpu: bool) -> JobRecord:
        with self._lock:
            if uses_gpu and self._gpu_busy_id:
                active = self._jobs.get(self._gpu_busy_id)
                if active and active.status in ("running", "queued"):
                    raise RuntimeError(
                        f"RTX 5060 üzerinde zaten aktif GPU görevi çalışıyor ({active.job_id}: {active.title})."
                    )
            job_id = f"{kind}_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
            rec = JobRecord(job_id=job_id, kind=kind, title=title, params=params, uses_gpu=uses_gpu, status="running", started_at=time.time())
            self._jobs[job_id] = rec
            if uses_gpu:
                self._gpu_busy_id = job_id

        t = threading.Thread(target=self._run_worker, args=(rec, wsl_script), daemon=True)
        t.start()
        return rec

    def _run_worker(self, rec: JobRecord, wsl_script: str):
        # Wrap script in its own WSL session when not already a session/group leader
        wrapped = (
            "import os, sys\n"
            "try:\n"
            "    os.setsid()\n"
            "except PermissionError:\n"
            "    pass\n"
            "print(f'__WSL_PGID__={os.getpgrp()}', flush=True)\n"
            + wsl_script
        )
        try:
            proc = subprocess.Popen(
                ["wsl", "-d", WSL_DISTRO, "-u", WSL_USER, "-e", "python3", "-u", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with self._lock:
                rec._proc = proc
            if proc.stdin:
                proc.stdin.write(wrapped)
                proc.stdin.close()

            if proc.stdout:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith("__WSL_PGID__="):
                        try:
                            rec.wsl_pgid = int(line.split("=", 1)[1])
                        except ValueError:
                            pass
                        continue
                    if line.startswith("__LAB_RESULT__="):
                        try:
                            rec.result = json.loads(line.split("=", 1)[1])
                        except Exception:
                            pass
                        continue
                    with self._lock:
                        rec.logs.append(line)
                        if len(rec.logs) > 600:
                            rec.logs = rec.logs[-500:]
            rc = proc.wait()
            with self._lock:
                rec.returncode = rc
                rec.finished_at = time.time()
                if rec._cancelled:
                    rec.status = "cancelled"
                elif rc == 0:
                    rec.status = "completed"
                else:
                    rec.status = "failed"
        except Exception as exc:
            with self._lock:
                rec.logs.append(f"[ERROR] {exc}")
                rec.finished_at = time.time()
                rec.status = "cancelled" if rec._cancelled else "failed"
        finally:
            with self._lock:
                if self._gpu_busy_id == rec.job_id:
                    self._gpu_busy_id = None
                rec._proc = None
                self._save_history()

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                raise KeyError(job_id)
            if rec.status not in ("running", "queued"):
                return rec.to_dict(include_logs=True)
            rec._cancelled = True
            pgid = rec.wsl_pgid
            proc = rec._proc

        if pgid:
            try:
                subprocess.run(
                    [
                        "wsl", "-d", WSL_DISTRO, "-u", WSL_USER, "-e",
                        "python3", "-c",
                        f"import os, signal; os.killpg({int(pgid)}, signal.SIGKILL)",
                    ],
                    timeout=5.0,
                    capture_output=True,
                )
            except Exception:
                pass
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        with self._lock:
            rec.status = "cancelled"
            rec.finished_at = rec.finished_at or time.time()
            if self._gpu_busy_id == job_id:
                self._gpu_busy_id = None
            self._save_history()
            return rec.to_dict(include_logs=True)


def build_polyselect_script(
    n_str: Optional[str],
    digits: int,
    degree: int,
    P: int,
    admax: int,
    ropteffort: int,
    threads: int,
    wall_timeout: int,
    save_name: str,
) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", save_name or f"lab_deg{degree}_{digits}d")
    if not safe_name.endswith(".poly"):
        safe_name += ".poly"
    return f"""
import json, pathlib, random, subprocess, sys, time
sys.path.insert(0, "/home/hakan")
from gnfs_polyselect import PolyselectHarness, split_poly_blocks

def is_prime(n, k=20):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % p == 0: return n == p
    d, r = n - 1, 0
    while d % 2 == 0: d //= 2; r += 1
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1: break
        else:
            return False
    return True

def gen_prime(d):
    bits = int(d * 3.3219)
    while True:
        x = random.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_prime(x): return x

n_raw = {n_str!r}
if n_raw and n_raw.strip():
    n_val = int(n_raw.strip())
else:
    d1 = {int(digits)} // 2
    d2 = {int(digits)} - d1
    n_val = gen_prime(d1) * gen_prime(d2)

print(f"Target N ({{len(str(n_val))}} digits), degree={int(degree)}, P={int(P)}, admax={int(admax)}", flush=True)
run_id = f"lab_ps_{{time.strftime('%H%M%S')}}"
h = PolyselectHarness()
raw = h.run_polyselect(
    n=n_val, degree={int(degree)}, P={int(P)},
    admin=0, admax={int(admax)}, incr=60, nq=100,
    maxtime=min({int(wall_timeout)}, 180), threads={int(threads)},
    run_id=run_id, wall_timeout={int(wall_timeout)},
)
blocks = split_poly_blocks(Path_txt := pathlib.Path(raw["polys_file"]).read_text())
print(f"Stage-1 polyselect produced {{len(blocks)}} candidates in {{raw.get('elapsed_s')}}s", flush=True)
if not blocks:
    raise RuntimeError("polyselect produced 0 candidates")

few = pathlib.Path(f"/tmp/{{run_id}}_few.polys")
opt = pathlib.Path(f"/tmp/{{run_id}}_opt.polys")
few.write_text("\\n\\n".join(blocks[:8]) + "\\n")
ropt_bin = "/home/hakan/cado-nfs-gpu/gpu-siever/build/cado-sieve/polyselect/polyselect_ropt"
with opt.open("w") as f:
    subprocess.run(
        [ropt_bin, "-inputpolys", str(few), "-ropteffort", str({int(ropteffort)}),
         "-area", "1e16", "-Bf", "2.7e8", "-Bg", "2.7e8", "-t", str({int(threads)})],
        stdout=f, stderr=subprocess.DEVNULL, timeout={int(wall_timeout)}, check=True
    )
opt_blocks = split_poly_blocks(opt.read_text())
if not opt_blocks:
    raise RuntimeError("polyselect_ropt produced 0 candidates")

out_poly = pathlib.Path("/home/hakan/gnfs_test") / {safe_name!r}
out_poly.write_text(opt_blocks[0] + "\\n")
print(f"Saved optimal polynomial to {{out_poly}}", flush=True)
print("__LAB_RESULT__=" + json.dumps({{"poly_path": str(out_poly), "n_digits": len(str(n_val)), "candidates": len(opt_blocks)}}), flush=True)
"""


def build_q_sampling_script(
    poly_path: str,
    csize: str,
    siever: str,
    n_per_block: int,
    threads: int,
    wall_timeout: int,
    lambda0_override: Optional[float],
    lambda1_override: Optional[float],
) -> str:
    return f"""
import json, os, sys, time
os.environ["GLAS_GPU_STATS"] = "1"
sys.path.insert(0, "/home/hakan")
import ladder_test
from q_sampling import QSamplingHarness

p = ladder_test.parse_params({csize!r})
qmin = int(float(p.get("qmin", p.get("qrange", 1000000))))
qwin = max(60000, int(qmin * 0.02))
regime = ladder_test.regime_from_params(p, qmin, qmin + qwin)
_lam0 = {lambda0_override!r}
_lam1 = {lambda1_override!r}
if _lam0 is not None:
    regime["lambda0"] = float(_lam0)
if _lam1 is not None:
    regime["lambda1"] = float(_lam1)

print(f"Q-Sampling preset={csize} siever={siever} poly={poly_path}", flush=True)
print(f"  lim=({{regime['lim0']}},{{regime['lim1']}}) lpb=({{regime['lpb0']}},{{regime['lpb1']}}) lambda=({{regime['lambda0']}},{{regime['lambda1']}})", flush=True)

h = QSamplingHarness(ladder_test.SIEVE_BIN_DIR, ladder_test.WORK, glas_path=ladder_test.GLAS_BIN)
degs = h.poly_degrees({poly_path!r})
for side, deg in sorted(degs.items()):
    if deg > 1:
        fb = h.ensure_factor_base({poly_path!r}, regime, side, threads={int(threads)}, wall_timeout=600)
        print(f"  side-{{side}} fb ready: {{fb}}", flush=True)

modes = ["glas", "las"] if {siever!r} == "both" else [{siever!r}]
results = {{}}
for mode in modes:
    run_id = f"lab_{csize}_{{time.strftime('%H%M%S')}}_{{mode}}"
    print(f"Running {{mode}} (run_id={{run_id}})...", flush=True)
    meta = h.run(
        {poly_path!r}, "custom", custom_params=regime,
        n_per_block={int(n_per_block)}, threads={int(threads)},
        wall_timeout={int(wall_timeout)}, run_id=run_id, siever=mode
    )
    rdir = ladder_test.WORK / "gnfs_runs" / run_id
    proj = json.loads((rdir / "projection.json").read_text()) if (rdir / "projection.json").exists() else {{}}
    results[mode] = {{
        "run_id": run_id,
        "run_dir": str(rdir),
        "ab_unique_rels_per_s": proj.get("weighted_ab_unique_rels_per_s"),
        "blocks": meta.get("blocks", []),
        "quarantined": meta.get("n_quarantined", 0),
    }}
    print(f"  {{mode}} done: ab/s={{results[mode]['ab_unique_rels_per_s']}}", flush=True)

print("__LAB_RESULT__=" + json.dumps(results), flush=True)
"""


def build_ladder_script(frm: str, to: str, max_rungs: int) -> str:
    return f"""
import json, subprocess, sys
cmd = ["python3", "-u", "/home/hakan/ladder_test.py", "--from", {frm!r}, "--to", {to!r}, "--max-rungs", str({int(max_rungs)})]
print("Executing:", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, cwd="/home/hakan", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for ln in p.stdout:
    print(ln, end="", flush=True)
rc = p.wait()
if rc != 0:
    raise SystemExit(rc)
print("__LAB_RESULT__=" + json.dumps({{"from": {frm!r}, "to": {to!r}, "returncode": rc}}), flush=True)
"""
