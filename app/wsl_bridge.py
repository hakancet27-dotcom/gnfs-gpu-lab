"""WSL2 & native Windows nvidia-smi bridge for GNFS GPU Lab.

All reads are strictly scoped to `/home/hakan/gnfs_test/` and
`/home/hakan/cado-records/` (plus `params.c*` under
`/home/hakan/cado-nfs-gpu/gpu-siever/params/`). Never deletes any cache.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

WSL_DISTRO = os.environ.get("GNFS_WSL_DISTRO", "Ubuntu")
WSL_USER = os.environ.get("GNFS_WSL_USER", "hakan")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
LEGACY_REPORTS_DIR = Path(r"C:\Users\hakan\rsa-key-hygiene-auditor\reports")
NATIVE_VRAM_CSV = (
    REPORTS_DIR / "native_vram_ladder.csv"
    if (REPORTS_DIR / "native_vram_ladder.csv").exists()
    else LEGACY_REPORTS_DIR / "native_vram_ladder.csv"
)


def _find_nvidia_smi() -> str:
    exe = shutil.which("nvidia-smi.exe") or shutil.which("nvidia-smi")
    if exe:
        return exe
    sys32 = Path(r"C:\Windows\System32\nvidia-smi.exe")
    return str(sys32) if sys32.exists() else "nvidia-smi.exe"


NVIDIA_SMI_BIN = _find_nvidia_smi()


def run_wsl_python(script: str, timeout: float = 30.0) -> str:
    """Execute a self-contained Python script inside WSL via stdin."""
    res = subprocess.run(
        ["wsl", "-d", WSL_DISTRO, "-u", WSL_USER, "-e", "python3", "-"],
        input=script,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"WSL python exited {res.returncode}: {err[:600]}")
    return res.stdout


def get_live_gpu() -> Dict[str, Any]:
    """Query native Windows nvidia-smi.exe for real RTX 5060 telemetry."""
    try:
        out = subprocess.check_output(
            [
                NVIDIA_SMI_BIN,
                "--query-gpu=timestamp,memory.used,memory.free,memory.total,"
                "utilization.gpu,temperature.gpu,power.draw,power.limit,name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=4.0,
        )
        line = out.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        def _num(val: str, cast=float):
            try:
                return cast(val)
            except (ValueError, TypeError):
                return None

        used = _num(parts[1], int)
        free = _num(parts[2], int)
        total = _num(parts[3], int)
        return {
            "stale": False,
            "timestamp": parts[0],
            "used_mb": used,
            "free_mb": free,
            "total_mb": total,
            "used_pct": round((used / total) * 100.0, 1) if (used is not None and total) else None,
            "gpu_util_pct": _num(parts[4], int),
            "temp_c": _num(parts[5], int),
            "power_w": _num(parts[6], float),
            "power_cap_w": _num(parts[7], float),
            "name": parts[8] if len(parts) > 8 else "GPU",
            "driver": parts[9] if len(parts) > 9 else "",
        }
    except Exception as exc:
        return {"stale": True, "error": str(exc)}


def read_native_vram_history() -> Dict[str, Any]:
    """Read native host 1 Hz VRAM log recorded during c210->c240 ladder."""
    if not NATIVE_VRAM_CSV.exists():
        return {"exists": False, "samples": [], "bursts": []}

    rows: List[Dict[str, Any]] = []
    with NATIVE_VRAM_CSV.open(encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)
        for r in reader:
            if len(r) < 5:
                continue
            try:
                used = int(r[1].strip().split()[0])
                free = int(r[2].strip().split()[0])
                total = int(r[3].strip().split()[0])
                util = int(r[4].strip().split()[0])
            except ValueError:
                continue
            rows.append({
                "ts": r[0].strip(),
                "used_mb": used,
                "free_mb": free,
                "total_mb": total,
                "util_pct": util,
            })

    bursts: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for row in rows:
        if row["used_mb"] > 2000:
            if cur is None:
                cur = {
                    "start": row["ts"],
                    "end": row["ts"],
                    "peak_used_mb": row["used_mb"],
                    "min_free_mb": row["free_mb"],
                    "samples": 1,
                }
            else:
                cur["end"] = row["ts"]
                cur["peak_used_mb"] = max(cur["peak_used_mb"], row["used_mb"])
                cur["min_free_mb"] = min(cur["min_free_mb"], row["free_mb"])
                cur["samples"] += 1
        elif cur is not None:
            bursts.append(cur)
            cur = None
    if cur is not None:
        bursts.append(cur)

    # Downsample keeping peaks if > 220 points
    if len(rows) > 220:
        step = max(1, len(rows) // 200)
        sampled = []
        for i in range(0, len(rows), step):
            chunk = rows[i:i + step]
            peak_row = max(chunk, key=lambda x: x["used_mb"])
            sampled.append(peak_row)
    else:
        sampled = rows

    return {
        "exists": True,
        "path": str(NATIVE_VRAM_CSV),
        "total_samples": len(rows),
        "samples": sampled,
        "bursts": bursts,
    }


def _native_windows_by_rung() -> Dict[str, Dict[str, Any]]:
    """Summarize recorded native host bursts for c210..c240."""
    hist = read_native_vram_history()
    bursts = hist.get("bursts", [])
    if not bursts:
        return {}
    # Known burst windows from 2026-12-06 13:29:55..13:40:41
    mapping: Dict[str, Dict[str, Any]] = {}
    c210_b = [b for b in bursts if "13:29:5" in b["start"] or "13:30:" in b["start"]]
    c220_b = [b for b in bursts if "13:33:" in b["start"] or "13:34:" in b["start"]]
    c230_b = [b for b in bursts if "13:39:" in b["start"] or "13:40:1" in b["start"]]
    c240_b = [b for b in bursts if "13:40:4" in b["start"]]
    for name, grp in [("c210", c210_b), ("c220", c220_b), ("c230", c230_b), ("c240", c240_b)]:
        if grp:
            mapping[name] = {
                "native_peak_used_mb": max(b["peak_used_mb"] for b in grp),
                "native_min_free_mb": min(b["min_free_mb"] for b in grp),
                "native_samples": sum(b["samples"] for b in grp),
            }
    return mapping


def read_ladder_results() -> Dict[str, Any]:
    """Read ladder_results.csv and enrich every rung with logs & telemetry."""
    script = r"""
import csv, json, pathlib, re

csv_path = pathlib.Path("/home/hakan/gnfs_test/ladder/ladder_results.csv")
pdir = pathlib.Path("/home/hakan/cado-nfs-gpu/gpu-siever/params")
rows = []
if csv_path.exists():
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(r))

def rung_num(c):
    m = re.search(r"(\d+)", c or "")
    return int(m.group(1)) if m else 0

rows.sort(key=lambda r: rung_num(r.get("basamak")))

def parse_glas_log(txt):
    info = {}
    m = re.search(r"GPU slots:\s*(\d+),\s*chunk\s*2\^(\d+),\s*([\d.]+)\s*GB per slot", txt)
    if m:
        info["n_slots"] = int(m.group(1))
        info["chunk_pow"] = int(m.group(2))
        info["slot_gb"] = float(m.group(3))
    m = re.search(r"GPU slot needs\s*(\d+)\s*bytes,\s*budget is\s*(\d+)", txt)
    if m:
        info["slot_need_bytes"] = int(m.group(1))
        info["slot_budget_bytes"] = int(m.group(2))
    m = re.search(r"Threads:\s*(\d+)\s*sievers,\s*(\d+)\s*workers", txt)
    if m:
        info["siever_threads"] = int(m.group(1))
        info["worker_threads"] = int(m.group(2))
    m2 = re.search(r"\((\d+)\s*survivors,\s*(\d+)\s*coprime,\s*(\d+)\s*facul calls\)", txt)
    if m2:
        info["survivors"] = int(m2.group(1))
        info["coprime"] = int(m2.group(2))
        info["facul_calls"] = int(m2.group(3))
    times = {}
    for k in ["transform", "fill", "region", "tiny", "resieve_s", "filter", "ecm"]:
        tm = re.search(rf"GPU {k}:\s*([\d.]+)\s*s", txt)
        if tm:
            times[k] = float(tm.group(1))
    if times:
        info["gpu_times_s"] = times
    bm = {}
    for side in ("0", "1"):
        m_b = re.search(rf"GPU bucket max {side}:\s*(\d+)\s*of\s*(\d+),\s*entries\s*(\d+)", txt)
        if m_b:
            bm[side] = {"max": int(m_b.group(1)), "cap": int(m_b.group(2)), "entries": int(m_b.group(3))}
    if bm:
        info["bucket_max"] = bm
    return info

enriched = []
for r in rows:
    c = r["basamak"]
    p_file = pdir / f"params.{c}"
    p_vals = {}
    if p_file.exists():
        pt = p_file.read_text(errors="replace")
        for k in ["degree", "lim0", "lim1", "lpb0", "lpb1", "mfb0", "mfb1", "lambda0", "lambda1", "I", "A", "qmin"]:
            m = re.search(rf"tasks\.(?:polyselect\.|sieve\.)?{k}\s*=\s*([0-9.eE+-]+)", pt)
            if m:
                p_vals[k] = m.group(1)
    r["params"] = p_vals

    g_dir = pathlib.Path(r.get("glas_run") or "")
    g_info = {}
    if g_dir.is_dir():
        mj = g_dir / "meta.json"
        if mj.exists():
            try:
                m = json.loads(mj.read_text())
                peaks = [b.get("vram_peak_mb") for b in m.get("blocks", []) if b.get("vram_peak_mb")]
                frees = [b.get("vram_min_free_mb") for b in m.get("blocks", []) if b.get("vram_min_free_mb") is not None]
                if peaks:
                    g_info["vram_peak_mb"] = max(peaks)
                if frees:
                    g_info["vram_min_free_mb"] = min(frees)
                g_info["poly"] = m.get("poly")
                g_info["poly_degrees"] = m.get("poly_degrees")
                g_info["elapsed_total_s"] = m.get("elapsed_total_s")
                g_info["quarantined"] = m.get("quarantined", [])
            except Exception:
                pass
        for lf in ["low.log", "mid.log", "high.log", "low_a_a.log"]:
            lp = g_dir / lf
            if lp.exists() and lp.stat().st_size > 0:
                parsed = parse_glas_log(lp.read_text(errors="replace"))
                if parsed:
                    g_info.update(parsed)
                    break
    r["glas_detail"] = g_info
    enriched.append(r)

print(json.dumps({"rungs": enriched}))
"""
    data = json.loads(run_wsl_python(script, timeout=20.0))
    native_map = _native_windows_by_rung()
    for r in data["rungs"]:
        c = r["basamak"]
        if c in native_map:
            r["native_host"] = native_map[c]
    return data


def inspect_ladder_rung(basamak: str) -> Dict[str, Any]:
    """Return full inspect payload (meta, projection, logs, sample rels) for a rung."""
    if not re.fullmatch(r"c\d{2,4}", basamak):
        raise ValueError(f"Invalid rung identifier: {basamak}")
    script = f"""
import csv, json, pathlib

csv_path = pathlib.Path("/home/hakan/gnfs_test/ladder/ladder_results.csv")
row = None
with csv_path.open() as f:
    for r in csv.DictReader(f):
        if r["basamak"] == {basamak!r}:
            row = dict(r)
            break
if not row:
    raise SystemExit("Rung not found")

out = {{"row": row, "glas": {{}}, "las": {{}}}}
for key, col in [("glas", "glas_run"), ("las", "las_run")]:
    d = pathlib.Path(row.get(col) or "")
    if d.is_dir():
        for name in ["meta.json", "projection.json"]:
            fp = d / name
            if fp.exists():
                try:
                    out[key][name] = json.loads(fp.read_text())
                except Exception:
                    out[key][name] = fp.read_text(errors="replace")[:4000]
        logs = {{}}
        for lf in sorted(d.glob("*.log")):
            if lf.stat().st_size > 0:
                lines = lf.read_text(errors="replace").splitlines()
                logs[lf.name] = "\\n".join(lines[-120:])
        out[key]["logs"] = logs
        rels_sample = []
        for rf in sorted(d.glob("*.rels")):
            if rf.stat().st_size > 0:
                rels_sample = rf.read_text(errors="replace").splitlines()[:30]
                out[key]["rels_file"] = str(rf)
                break
        out[key]["rels_sample"] = rels_sample
print(json.dumps(out))
"""
    return json.loads(run_wsl_python(script, timeout=20.0))


def read_params_catalog() -> Dict[str, Any]:
    """Read all 22 params.cNNN files and compute VRAM estimates & GPU tier fit."""
    script = r"""
import json, math, pathlib, re

pdir = pathlib.Path("/home/hakan/cado-nfs-gpu/gpu-siever/params")
files = sorted(pdir.glob("params.c*"), key=lambda p: int(p.name.rsplit(".", 1)[1][1:]))

def pnt(x):
    return x / math.log(x) if x > 2 else 0.0

measured_slots = {
    "c195": {"slot_gb": 0.80, "n_slots": 6, "native_peak_mb": 6389, "status": "PASS (with lambda=2.2)"},
    "c210": {"slot_gb": 4.79, "n_slots": 1, "native_peak_mb": 6837, "status": "PASS"},
    "c220": {"slot_gb": 3.66, "n_slots": 1, "native_peak_mb": 6045, "status": "PASS"},
    "c230": {"slot_gb": 3.68, "n_slots": 1, "native_peak_mb": 7039, "status": "PASS"},
    "c240": {"slot_gb": 5.00, "n_slots": 0, "native_peak_mb": None, "status": "FAIL (VRAM 5.00 > 3.21 GiB)"},
}

items = []
for p in files:
    csize = "c" + p.name.rsplit(".", 1)[1][1:]
    digits = int(csize[1:])
    txt = p.read_text(errors="replace")
    vals = {}
    for k in ["degree", "P", "admax", "lim0", "lim1", "lpb0", "lpb1", "mfb0", "mfb1",
              "lambda0", "lambda1", "I", "A", "qmin", "sqside"]:
        m = re.search(rf"tasks\.(?:polyselect\.|sieve\.)?{k}\s*=\s*([0-9.eE+-]+)", txt)
        if m:
            vals[k] = m.group(1)
    lim0 = int(float(vals.get("lim0", 0)))
    lim1 = int(float(vals.get("lim1", 0)))
    lpb0 = int(float(vals.get("lpb0", 30)))
    lpb1 = int(float(vals.get("lpb1", 30)))
    mfb0 = int(float(vals.get("mfb0", 60)))
    mfb1 = int(float(vals.get("mfb1", 60)))
    I_val = int(float(vals["I"])) if "I" in vals else None
    A_val = int(float(vals["A"])) if "A" in vals else (2 * I_val - 1 if I_val else None)
    lam0_exp = float(vals["lambda0"]) if "lambda0" in vals else None
    lam1_exp = float(vals["lambda1"]) if "lambda1" in vals else None
    lam0_rec = lam0_exp if lam0_exp else round(mfb0 / lpb0, 2)
    lam1_rec = lam1_exp if lam1_exp else round(mfb1 / lpb1, 2)

    # Calibrated empirical VRAM estimate:
    # FB entries = pi(lim0) + pi(lim1), ~18.5 B/entry on device + ~0.75 GiB CUDA context
    fb_entries = pnt(lim0) + pnt(lim1)
    est_fb_gb = round(0.75 + (fb_entries * 18.5) / (2**30), 2)
    # 1 minimum chunk (2^24) slot scales mostly with FB count + bucket slabs
    est_min_slot_gb = measured_slots[csize]["slot_gb"] if csize in measured_slots else round(0.45 + (fb_entries * 24.5) / (2**30), 2)
    est_total_min_gb = round(est_fb_gb + est_min_slot_gb, 2)
    # 1.25 safety factor for 80% budget rule
    rec_gpu_gb = round((est_fb_gb + est_min_slot_gb / 0.8), 2)

    items.append({
        "csize": csize,
        "digits": digits,
        "degree": int(float(vals.get("degree", 5))),
        "lim0": lim0,
        "lim1": lim1,
        "lpb0": lpb0,
        "lpb1": lpb1,
        "mfb0": mfb0,
        "mfb1": mfb1,
        "lambda0_explicit": lam0_exp,
        "lambda1_explicit": lam1_exp,
        "lambda0_rec": lam0_rec,
        "lambda1_rec": lam1_rec,
        "I": I_val,
        "A": A_val,
        "qmin": int(float(vals.get("qmin", 0))) if "qmin" in vals else None,
        "sqside": int(float(vals.get("sqside", 1))),
        "est_fb_gb": est_fb_gb,
        "est_min_slot_gb": est_min_slot_gb,
        "est_total_min_gb": est_total_min_gb,
        "rec_gpu_gb": rec_gpu_gb,
        "measured": measured_slots.get(csize),
        "fits": {
            "8gb": (measured_slots[csize]["status"].startswith("PASS") if csize in measured_slots else rec_gpu_gb <= 7.4),
            "24gb": rec_gpu_gb <= 22.5,
            "48gb": rec_gpu_gb <= 46.0,
            "80gb": rec_gpu_gb <= 78.0,
        },
    })

print(json.dumps({"params": items}))
"""
    return json.loads(run_wsl_python(script, timeout=20.0))


def list_poly_files() -> Dict[str, Any]:
    """List available .poly files in /home/hakan/gnfs_test and /home/hakan/cado-records."""
    script = r"""
import json, pathlib, re

roots = [
    ("gnfs_test", pathlib.Path("/home/hakan/gnfs_test")),
    ("cado-records", pathlib.Path("/home/hakan/cado-records")),
]
polys = []
for src, root in roots:
    if not root.exists():
        continue
    it = root.glob("*.poly") if src == "gnfs_test" else root.rglob("*.poly")
    for p in sorted(it):
        txt = p.read_text(errors="replace")
        n_m = re.search(r"^n\s*:\s*(\d+)", txt, re.M)
        sk_m = re.search(r"^skew\s*:\s*([0-9.eE+-]+)", txt, re.M)
        me_m = re.search(r"Murphy\s*E\s*\(.*?\)\s*=\s*([0-9.eE+-]+)", txt, re.I)
        c_degs = [int(m.group(1)) for m in re.finditer(r"^c(\d+)\s*:", txt, re.M)]
        p1_m = re.search(r"^poly1\s*:\s*(.+)$", txt, re.M)
        deg = max(c_degs) if c_degs else (len(p1_m.group(1).split(",")) - 1 if p1_m else None)
        polys.append({
            "path": str(p),
            "name": p.name,
            "source": src,
            "degree": deg,
            "n_digits": len(n_m.group(1)) if n_m else None,
            "skew": float(sk_m.group(1)) if sk_m else None,
            "murphy_e_ref": float(me_m.group(1)) if me_m else None,
            "size_bytes": p.stat().st_size,
        })
print(json.dumps({"polys": polys}))
"""
    return json.loads(run_wsl_python(script, timeout=20.0))


def read_poly_content(wsl_path: str) -> Dict[str, Any]:
    """Safely read and parse a .poly file from allowed WSL directories."""
    script = f"""
import json, pathlib, re

ALLOWED = [pathlib.Path("/home/hakan/gnfs_test").resolve(), pathlib.Path("/home/hakan/cado-records").resolve()]
p = pathlib.Path({wsl_path!r}).resolve()
if not any(p == root or root in p.parents for root in ALLOWED):
    raise SystemExit("Access denied: path outside allowed directories")
if not p.exists() or not p.is_file():
    raise SystemExit("File not found")
txt = p.read_text(errors="replace")
n_m = re.search(r"^n\\s*:\\s*(\\d+)", txt, re.M)
sk_m = re.search(r"^skew\\s*:\\s*([0-9.eE+-]+)", txt, re.M)
c_degs = [int(m.group(1)) for m in re.finditer(r"^c(\\d+)\\s*:", txt, re.M)]
p1_m = re.search(r"^poly1\\s*:\\s*(.+)$", txt, re.M)
deg = max(c_degs) if c_degs else (len(p1_m.group(1).split(",")) - 1 if p1_m else None)
print(json.dumps({{
    "path": str(p),
    "name": p.name,
    "n_digits": len(n_m.group(1)) if n_m else None,
    "skew": float(sk_m.group(1)) if sk_m else None,
    "degree": deg,
    "content": txt[:32768],
}}))
"""
    return json.loads(run_wsl_python(script, timeout=15.0))


def read_allowed_file(wsl_path: str, max_lines: int = 250) -> Dict[str, Any]:
    """Safely inspect a log/rels/json/poly file inside gnfs_test or cado-records."""
    script = f"""
import json, pathlib

ALLOWED = [pathlib.Path("/home/hakan/gnfs_test").resolve(), pathlib.Path("/home/hakan/cado-records").resolve()]
EXTS = {{".log", ".rels", ".json", ".poly", ".txt", ".csv"}}
p = pathlib.Path({wsl_path!r}).resolve()
if not any(p == root or root in p.parents for root in ALLOWED):
    raise SystemExit("Access denied")
if p.suffix.lower() not in EXTS or not p.is_file():
    raise SystemExit("Unsupported or missing file")
lines = p.read_text(errors="replace").splitlines()
cap = {int(max_lines)}
truncated = len(lines) > cap
shown = lines[:cap] if truncated else lines
print(json.dumps({{
    "path": str(p),
    "total_lines": len(lines),
    "truncated": truncated,
    "content": "\\n".join(shown),
}}))
"""
    return json.loads(run_wsl_python(script, timeout=15.0))


def evaluate_murphy_e(
    poly_path: Optional[str],
    poly_text: Optional[str],
    bf: float = 2.1e9,
    bg: float = 1.8e9,
    area: float = 2.4e19,
    samples: int = 1000,
) -> Dict[str, Any]:
    """Compute real Murphy-E and CADO alpha values inside WSL."""
    script = f"""
import json, pathlib, sys, time
sys.path.insert(0, "/home/hakan")
from gnfs_optimizer import GnfOptimizer, PolyFile

poly_path = {poly_path!r}
poly_text = {poly_text!r}
if poly_text:
    tmp = pathlib.Path("/tmp/gnfs_lab_eval.poly")
    tmp.write_text(poly_text)
    target = str(tmp)
else:
    ALLOWED = [pathlib.Path("/home/hakan/gnfs_test").resolve(), pathlib.Path("/home/hakan/cado-records").resolve()]
    p = pathlib.Path(poly_path).resolve()
    if not any(p == root or root in p.parents for root in ALLOWED):
        raise SystemExit("Access denied: poly outside allowed directories")
    target = str(p)

t0 = time.monotonic()
pf = PolyFile(target)
opt = GnfOptimizer()
alpha0, alpha1 = opt.compute_alpha(target, opt.B)
me = opt.murphy_e(target, {float(bf)}, {float(bg)}, {float(area)}, K={int(samples)})
elapsed = round(time.monotonic() - t0, 3)

print(json.dumps({{
    "poly_path": target,
    "n_digits": len(str(pf.n)) if pf.n else None,
    "skew": pf.skew,
    "alpha_poly0": alpha0,
    "alpha_poly1": alpha1,
    "murphy_e_computed": me,
    "murphy_e_reference": pf.murphy_e_ref,
    "relative_error_pct": (round(abs(me - pf.murphy_e_ref) / pf.murphy_e_ref * 100.0, 2) if pf.murphy_e_ref else None),
    "bf": {float(bf)},
    "bg": {float(bg)},
    "area": {float(area)},
    "samples": {int(samples)},
    "elapsed_s": elapsed,
}}))
"""
    return json.loads(run_wsl_python(script, timeout=45.0))


def _load_json_report(name: str) -> Optional[Dict[str, Any]]:
    for base in (REPORTS_DIR, LEGACY_REPORTS_DIR):
        p = base / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def _load_bench_json(rel_path: str) -> Optional[Dict[str, Any]]:
    """Load an archived JSON record under PROJECT_ROOT/benchmarks."""
    p = PROJECT_ROOT / "benchmarks" / rel_path
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_csv_report(name: str) -> List[Dict[str, str]]:
    for base in (REPORTS_DIR, LEGACY_REPORTS_DIR):
        p = base / name
        if p.exists():
            try:
                with p.open(encoding="utf-8-sig", errors="replace") as f:
                    return list(csv.DictReader(f))
            except Exception:
                return []
    return []


def _build_amdahl_model() -> Dict[str, Any]:
    """Compute transparent Amdahl weighted H100/B200 speedup & sensitivity table."""
    specs = [
        ("Muhafazakâr", "core", 0.08, 0.80, 0.12, 1.05, 1.01, 1.00, 1.00, "En düşük çekirdek (%5) + küçük polinom (+%1) beklentisi"),
        ("Beklenen (Orta)", "core", 0.08, 0.80, 0.12, 1.11, 1.02, 1.00, 1.00, "Ölçülen Opt 3 ortalaması (+%11) + güvenli +%2 E' payı"),
        ("İyimser", "core", 0.08, 0.80, 0.12, 1.12, 1.04, 1.05, 1.00, "Yüksek Opt 3 + aday havuzu (+%4) + hafif rejim (+%5)"),
        ("Duyarlılık: Süre Kısaltma", "sensitivity", 0.08, 0.80, 0.12, 1.11, 1.00, 1.00, 1.00, "gpu-ropt (%50 gps1 + %50 ropt 1.89×) yalnız T_poly'yi 0.0612'ye kısaltır (s_E=1.00)"),
        ("Duyarlılık: Büyük Eleme Payı", "sensitivity", 0.05, 0.85, 0.10, 1.11, 1.02, 1.00, 1.00, "RSA-896'da eleme ağırlığının %85'e çıkması durumu"),
        ("Ölçülen H100 SXM5 (Gerçek)", "measured", 0.08, 0.80, 0.12, 1.04, 1.00, 1.00, 1.00, "H100'de ölçülen c210 (+%5.25) / RSA-240 (+%2.72) ortalaması (1.04×) + gpu-ropt e3 2.18× (T_poly=0.0583)"),
    ]
    scenarios = []
    for name, kind, wp, ws, wl, s_opt3, s_e, s_reg, s_la, note in specs:
        if "Süre Kısaltma" in name:
            t_poly = round(wp * (0.5 + 0.5 / 1.89), 4)
        elif "Ölçülen H100" in name:
            t_poly = round(wp * (0.5 + 0.5 / 2.18), 4)
        else:
            t_poly = round(wp, 4)
        s_sieve = s_opt3 * s_e * s_reg
        t_new = t_poly + (ws / s_sieve) + (wl / s_la)
        speedup = 1.0 / t_new
        delta_pct = (t_new - 1.0) * 100.0
        scenarios.append({
            "name": name,
            "kind": kind,
            "weights_str": f"{wp:.2f} / {ws:.2f} / {wl:.2f}",
            "s_opt3": f"{s_opt3:.2f}×",
            "s_e": f"{s_e:.2f}×",
            "s_reg": f"{s_reg:.2f}×",
            "t_poly": round(t_poly, 4),
            "s_sieve": round(s_sieve, 4),
            "t_new": round(t_new, 4),
            "cost_delta_pct": round(delta_pct, 1),
            "speedup_x": round(speedup, 3),
            "note": note,
        })
    return {
        "weights": {
            "poly": 0.08,
            "sieve": 0.80,
            "la": 0.12,
            "s_la": 1.00,
            "source": "RSA-240 referans faz dağılımı (Boudot et al., 2020)",
        },
        "formula": "T_yeni = (w_poly / S_poly) + (w_sieve / (s_opt3 × s_E × s_reg)) + (w_la / S_la)   |   Hızlanma = 1 / T_yeni",
        "no_double_count_rule": (
            "Çifte Sayım Yasağı: gpu-ropt (1.86×–1.93×) ya T_poly = 0.08 bütçesini sabit tutup ~2× aday tarayarak "
            "ek s_E (%1–4) üretir, ya da s_E = 1.00 tutularak yalnızca T_poly'yi 0.0612'ye indirir; ikisi aynı senaryoda birden sayılmaz."
        ),
        "scenarios": scenarios,
    }


def read_paper_draft() -> Dict[str, Any]:
    """Read and parse the living scientific paper Markdown from reports/PAPER_DRAFT.md."""
    p = REPORTS_DIR / "PAPER_DRAFT.md"
    if not p.exists():
        return {
            "exists": False,
            "path": str(p),
            "title": "Bilimsel Makale Taslağı Henüz Oluşturulmadı",
            "version": "—",
            "meta_line": "",
            "updated_at": "—",
            "word_count": 0,
            "sections": [],
            "raw_markdown": "",
        }

    raw = p.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title = "GNFS GPU Lab — Bilimsel Makale Taslağı"
    meta_lines: List[str] = []
    sections: List[Dict[str, str]] = []
    cur_title: Optional[str] = None
    cur_buf: List[str] = []
    in_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("# ") and title == "GNFS GPU Lab — Bilimsel Makale Taslağı":
            title = line[2:].strip()
            continue
        if not in_fence and cur_title is None and line.startswith("> "):
            meta_lines.append(line[2:].strip())
            continue
        if not in_fence and line.startswith("## "):
            if cur_title is not None:
                sections.append({
                    "id": f"paper-sec-{len(sections) + 1}",
                    "title": cur_title,
                    "markdown": "\n".join(cur_buf).strip(),
                })
            cur_title = line[3:].strip()
            cur_buf = []
            continue
        if cur_title is not None:
            cur_buf.append(line)

    if cur_title is not None:
        sections.append({
            "id": f"paper-sec-{len(sections) + 1}",
            "title": cur_title,
            "markdown": "\n".join(cur_buf).strip(),
        })

    meta_joined = " · ".join(meta_lines)
    ver_match = re.search(r"Sürüm:\*\*\s*([^·\n]+)", meta_joined)
    version = ver_match.group(1).strip() if ver_match else "Canlı Taslak"
    mt = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    words = len(re.findall(r"\S+", raw))
    return {
        "exists": True,
        "path": str(p),
        "title": title,
        "version": version,
        "meta_line": meta_joined.replace("**", ""),
        "updated_at": mt,
        "word_count": words,
        "sections": sections,
        "raw_markdown": raw,
    }


def read_research_journal() -> Dict[str, Any]:
    """Assemble live Research Journal & RSA-896 progress metrics from local report files."""
    ropt_bench = _load_json_report("gpu_ropt_bench.json") or {}
    phase1 = _load_json_report("ropt_phase1_report.json") or {}
    exp3 = _load_json_report("exp3_validation_and_roofline.json") or {}
    opt3_bench = _load_json_report("glas_opt3_bench.json") or {}
    sonnet3 = _load_json_report("sonnet_3checks_report.json") or {}
    cap230 = _load_json_report("final_capstone_c230_report.json") or {}
    p4_h100 = _load_json_report("phase4_h100_report.json") or {}
    c133_rec = _load_bench_json("a100-sm80-primorial331/c133_result.json") or {}
    c150_rec = _load_bench_json("a100-sm80-primorial401/c150_result.json") or {}
    regime_rows = _load_csv_report("gpu_regime_bench_results.csv")
    vram_hist = read_native_vram_history()

    t2_rows = ropt_bench.get("test2_8poly_ablation", [])
    t3 = ropt_bench.get("test3_60s_competition", {})
    parity = ropt_bench.get("step2_parity_prof_top2", {})
    prof1 = ropt_bench.get("step1_profile_prof_top2", {})

    gpu_e1 = next((r for r in t2_rows if r.get("name") == "gpu_full_e1"), {})
    gpu_e3 = next((r for r in t2_rows if r.get("name") == "gpu_full_e3"), {})

    base_c210 = phase1.get("baseline_c210_poly", {})
    val_base = base_c210.get("val_baseline", {})
    val_opt_basepoly = base_c210.get("val_lpb_33_34_opt", {})
    best_new = phase1.get("best_new_poly", {})
    new_vals = best_new.get("glas_val", [])
    new_rw16 = next((v for v in new_vals if v.get("label") == "new_poly_rw16"), {})
    new_3334 = next((v for v in new_vals if v.get("label") == "new_poly_hat1xhat2_33_34"), {})

    # Phase 2B c210_best_3x & Phase 3 c230 metrics
    exp3_vals = exp3.get("step1_best3x_glas_val_49q", [])
    b3x_rw16 = next((v for v in exp3_vals if v.get("label") == "best3x_rw16"), {})
    b3x_3334 = next((v for v in exp3_vals if v.get("label") == "best3x_lpb33_34"), {})
    plat = exp3.get("step2_400_poly_plateau_curve", {})

    cap_sum = cap230.get("summary", {})
    c230_e2e = cap_sum.get("c230_e2e_progression_45q", {})
    c230_base = c230_e2e.get("existing_poly_stock_hmr0", {})
    c230_best = c230_e2e.get("best_poly_lpb34_35_opt_hmr1", {})
    c230_drop_pct = c230_e2e.get("overall_cost_reduction_pct", 60.0)
    c230_speedup = c230_e2e.get("overall_speedup_best_vs_existing_stock", 2.50)

    c210_base_days = val_base.get("proj_gpu_days", 318.4)
    c210_best_days = b3x_3334.get("proj_gpu_days") or new_3334.get("proj_gpu_days") or 177.85
    c210_drop_pct = (
        round((1.0 - c210_best_days / c210_base_days) * 100.0, 1)
        if c210_base_days and c210_best_days
        else 44.1
    )

    gpu_ropt_table: List[Dict[str, Any]] = []
    for r in t2_rows:
        eff = 3 if str(r.get("name", "")).endswith("_e3") else 1
        gpu_ropt_table.append({
            "test": "Test 2 (8 Polinom)",
            "name": r.get("name"),
            "effort": eff,
            "wall_s": r.get("wall_s"),
            "wall_speedup": r.get("wall_speedup_vs_cpu"),
            "total_cpu_s": r.get("total_cpu_s"),
            "stage1_s": r.get("stage1_s"),
            "tuning_s": r.get("tuning_s"),
            "stage2_s": r.get("stage2_s"),
            "stage2_speedup": r.get("stage2_speedup_vs_cpu"),
            "polys_completed": 8,
            "best_MurphyE": r.get("best_MurphyE"),
            "best_Eprime": r.get("best_Eprime"),
            "parity_8of8": r.get("exact_8of8_murphy_parity"),
        })
    for key in ("cpu_60s", "gpu_60s"):
        r3 = t3.get(key)
        if r3:
            gpu_ropt_table.append({
                "test": "Test 3 (60s Yarış)",
                "name": r3.get("name"),
                "effort": 1,
                "wall_s": r3.get("wall_s"),
                "wall_speedup": None,
                "total_cpu_s": None,
                "stage1_s": None,
                "tuning_s": None,
                "stage2_s": None,
                "stage2_speedup": None,
                "polys_completed": r3.get("n_completed"),
                "best_MurphyE": r3.get("best_MurphyE"),
                "best_Eprime": r3.get("best_Eprime"),
                "parity_8of8": None,
            })

    poly_regime_table: List[Dict[str, Any]] = []
    if val_base:
        poly_regime_table.append({
            "basamak": "c210 (VAL 47q)",
            "label": "Stok Polinom + Stok Rejim",
            "lpb": "34 / 35",
            "rw16": "Hayır",
            "ab_steady": val_base.get("ab_per_s_steady"),
            "ab_gpu": val_base.get("ab_per_s_gpu"),
            "proj_gpu_days": val_base.get("proj_gpu_days"),
            "overflows": 0,
            "note": f"E'={base_c210.get('eprime', 0):.3e}",
        })
    val_rw16 = base_c210.get("val_rw16_only", {})
    if val_rw16:
        poly_regime_table.append({
            "basamak": "c210 (VAL 47q)",
            "label": "Stok Polinom + rw16",
            "lpb": "34 / 35",
            "rw16": "GLAS_FILL_ROW_WINDOW=16",
            "ab_steady": val_rw16.get("ab_per_s_steady"),
            "ab_gpu": val_rw16.get("ab_per_s_gpu"),
            "proj_gpu_days": val_rw16.get("proj_gpu_days"),
            "overflows": 0,
            "note": "+4.5% saf GPU ab/s",
        })
    if val_opt_basepoly:
        poly_regime_table.append({
            "basamak": "c210 (VAL 47q)",
            "label": "Stok Polinom + lpb(33,34)+rw16",
            "lpb": "33 / 34",
            "rw16": "Evet (16)",
            "ab_steady": val_opt_basepoly.get("ab_per_s_steady"),
            "ab_gpu": val_opt_basepoly.get("ab_per_s_gpu"),
            "proj_gpu_days": val_opt_basepoly.get("proj_gpu_days"),
            "overflows": 0,
            "note": "Hedef ilişki/matris %-48.5",
        })
    if new_rw16:
        poly_regime_table.append({
            "basamak": "c210 (VAL 48q)",
            "label": "Yeni Polinom (c210_best_new) + rw16",
            "lpb": "34 / 35",
            "rw16": "Evet (16)",
            "ab_steady": round(new_rw16.get("ab_per_s_steady", 0), 2),
            "ab_gpu": round(new_rw16.get("ab_per_s_gpu", 0), 2),
            "proj_gpu_days": new_rw16.get("proj_gpu_days"),
            "overflows": new_rw16.get("overflows", 0),
            "note": f"E'={best_new.get('eprime', 0):.3e} (+21.1%)",
        })
    if new_3334:
        poly_regime_table.append({
            "basamak": "c210 (VAL 48q)",
            "label": "Yeni Polinom (best_new) + lpb(33,34)+rw16",
            "lpb": "33 / 34",
            "rw16": "Evet (16)",
            "ab_steady": round(new_3334.get("ab_per_s_steady", 0), 2),
            "ab_gpu": round(new_3334.get("ab_per_s_gpu", 0), 2),
            "proj_gpu_days": new_3334.get("proj_gpu_days"),
            "overflows": new_3334.get("overflows", 0),
            "note": "İlk polinom turu (-%25.0)",
        })
    if b3x_rw16:
        poly_regime_table.append({
            "basamak": "c210 (VAL 49q)",
            "label": "c210_best_3x (201 aday havuzu) + rw16",
            "lpb": "34 / 35",
            "rw16": "Evet (16)",
            "ab_steady": round(b3x_rw16.get("ab_per_s_steady", 0), 2),
            "ab_gpu": round(b3x_rw16.get("ab_per_s_steady", 0), 2),
            "proj_gpu_days": b3x_rw16.get("proj_gpu_days"),
            "overflows": b3x_rw16.get("overflows", 0),
            "note": "E'=4.333e-09 (+50.6%)",
        })
    if b3x_3334:
        poly_regime_table.append({
            "basamak": "c210 (VAL 49q)",
            "label": "c210_best_3x + lpb(33,34)+rw16",
            "lpb": "33 / 34",
            "rw16": "Evet (16)",
            "ab_steady": round(b3x_3334.get("ab_per_s_steady", 0), 2),
            "ab_gpu": round(b3x_3334.get("ab_per_s_steady", 0), 2),
            "proj_gpu_days": b3x_3334.get("proj_gpu_days"),
            "overflows": b3x_3334.get("overflows", 0),
            "note": f"c210 rekor (-%{c210_drop_pct})",
        })
    if c230_base:
        poly_regime_table.append({
            "basamak": "c230 (46q)",
            "label": "Stok c230.poly + glas-gpu (stock_hmr0)",
            "lpb": "34 / 35",
            "rw16": "Hayır (chunk 2^24)",
            "ab_steady": c230_base.get("ab_per_s"),
            "ab_gpu": c230_base.get("ab_per_s"),
            "proj_gpu_days": c230_base.get("proj_gpu_days_5060_laptop"),
            "overflows": 0,
            "note": "E'=1.205e-11 (8 aday havuz)",
        })
    c230_opt0 = c230_e2e.get("best_poly_lpb34_35_stock_hmr0", {})
    if c230_opt0:
        poly_regime_table.append({
            "basamak": "c230 (45q)",
            "label": "c230_best.poly (251 aday) + stock_hmr0",
            "lpb": "34 / 35",
            "rw16": "Hayır (chunk 2^24)",
            "ab_steady": c230_opt0.get("ab_per_s"),
            "ab_gpu": c230_opt0.get("ab_per_s"),
            "proj_gpu_days": c230_opt0.get("proj_gpu_days_5060_laptop"),
            "overflows": 0,
            "note": "E'=2.153e-11 (+78.7%)",
        })
    if c230_best:
        poly_regime_table.append({
            "basamak": "c230 (45q)",
            "label": "c230_best.poly + glas-gpu-opt (opt_hmr1)",
            "lpb": "34 / 35",
            "rw16": "Opt3 + HOST_MR=1",
            "ab_steady": c230_best.get("ab_per_s"),
            "ab_gpu": c230_best.get("ab_per_s"),
            "proj_gpu_days": c230_best.get("proj_gpu_days_5060_laptop"),
            "overflows": 0,
            "note": f"c230 rekor (-%{c230_drop_pct} · {c230_speedup:.2f}×)",
        })
    c230_3536 = c230_e2e.get("best_poly_lpb35_36_opt_hmr1", {})
    if c230_3536:
        poly_regime_table.append({
            "basamak": "c230 (45q)",
            "label": "c230_best.poly + lpb(35,36) + opt_hmr1",
            "lpb": "35 / 36",
            "rw16": "Opt3 + HOST_MR=1",
            "ab_steady": c230_3536.get("ab_per_s"),
            "ab_gpu": c230_3536.get("ab_per_s"),
            "proj_gpu_days": c230_3536.get("proj_gpu_days_5060_laptop"),
            "overflows": 0,
            "note": "428 ilişki · chunk 2^24",
        })
    for r in regime_rows:
        if r.get("csize") == "c195" and r.get("split") == "val":
            poly_regime_table.append({
                "basamak": "c195 (VAL 49q)",
                "label": f"c195 {r.get('label')}",
                "lpb": f"{r.get('lpb0')} / {r.get('lpb1')}",
                "rw16": "Hayır",
                "ab_steady": round(float(r.get("ab_per_s_steady") or 0), 2),
                "ab_gpu": round(float(r.get("ab_per_s_gpu") or 0), 2),
                "proj_gpu_days": float(r.get("proj_gpu_days") or 0),
                "overflows": int(r.get("overflows") or 0),
                "note": f"A={r.get('A')}, lam={r.get('lambda0')}/{r.get('lambda1')}",
            })

    # Opt 3 benchmark table (4-way x 2-rep means + c230 45q)
    opt3_bench_table: List[Dict[str, Any]] = []
    opt3_regs = opt3_bench.get("regimes", {})
    reg_labels = [
        ("c195_6slot", "c195 (6-slot × 0.80 GB, 49q)"),
        ("c210_rw16", "c210_rw16 (1-slot × 4.80 GB, 49q)"),
        ("c210_lpb33_34", "c210_lpb33_34 (1-slot × 4.80 GB, 49q)"),
    ]
    for rkey, rlabel in reg_labels:
        cfgs = opt3_regs.get(rkey, {}).get("configs", {})
        for cname in ("stock_hmr0", "stock_hmr1", "opt_hmr0", "opt_hmr1"):
            m = cfgs.get(cname, {}).get("mean")
            if m:
                opt3_bench_table.append({
                    "regime": rlabel,
                    "config": cname,
                    "steady_s": m.get("steady_s"),
                    "ab_per_s": m.get("ab_per_s_steady"),
                    "gain_pct": m.get("ab_per_s_gain_vs_stock_hmr0_pct"),
                    "resieve_s": m.get("resieve_s"),
                    "filter_s": m.get("filter_s"),
                    "proc_thr_s": m.get("thr_process_s"),
                    "proj_gpu_days": m.get("proj_gpu_days"),
                })
    c230_45q_3435 = cap230.get("c230_45q_full_details", {}).get("lpb34_35_base", {})
    if c230_45q_3435:
        base_r = c230_45q_3435.get("stock_hmr0", {}).get("ab_per_s") or 1.0
        for cname in ("stock_hmr0", "opt_hmr0", "opt_hmr1"):
            m = c230_45q_3435.get(cname)
            if m:
                opt3_bench_table.append({
                    "regime": "c230_best lpb34/35 (chunk 2^24, 45q)",
                    "config": cname,
                    "steady_s": m.get("steady_s"),
                    "ab_per_s": m.get("ab_per_s"),
                    "gain_pct": round((m.get("ab_per_s", 0) / base_r - 1.0) * 100.0, 2),
                    "resieve_s": m.get("resieve_s"),
                    "filter_s": m.get("filter_s"),
                    "proc_thr_s": m.get("thr_process_s"),
                    "proj_gpu_days": m.get("proj_gpu_days"),
                })

    # Chunk slope table (GLAS_GPU_SLOTS=1, 4 points + H100/B200 extrapolation)
    cs_info = cap_sum.get("c210_chunk_slope_GLAS_GPU_SLOTS_1", {})
    cs_fit = cs_info.get("fit", {})
    chunk_slope_table: List[Dict[str, Any]] = []
    for p in cs_info.get("points", []):
        chunk_slope_table.append({
            "chunk": f"2^{p.get('chunk_log2')}",
            "sweeps_per_sq": p.get("sweeps_per_sq"),
            "fill_s": p.get("fill_s"),
            "region_s": p.get("region_s"),
            "steady_s": p.get("steady_s"),
            "ab_per_s": p.get("ab_per_s"),
            "kind": "Ölçülen (GLAS_GPU_SLOTS=1)",
        })
    if cs_fit:
        chunk_slope_table.append({
            "chunk": "2^31 (H100/B200)",
            "sweeps_per_sq": 1,
            "fill_s": cs_fit.get("extrap_chunk_2p31_fill_s"),
            "region_s": "~1.98 (sabit)",
            "steady_s": None,
            "ab_per_s": None,
            "kind": f"OLS Ekstrapolasyon (R^2={cs_fit.get('r_squared')})",
        })
    hw = cap_sum.get("hardware", sonnet3.get("check1_sm120_hardware_props", {}))
    chunk_slope_meta = (
        f"OLS: fill_s = {cs_fit.get('a_area_work_s', 2.2321)} + {cs_fit.get('b_per_sweep_overhead_s', 0.03318)} × sweeps "
        f"(R²={cs_fit.get('r_squared', 0.994972)}) · 2^31/2^24 fill oranı={cs_info.get('extrap_1_vs_128_fill_ratio', 0.3496)}× · "
        f"sm_120 SMEM={hw.get('MaxSharedMemoryPerMultiprocessor', 102400)//1024} KB/SM, L2={hw.get('L2CacheSize', 33554432)//1048576} MiB"
        if cs_fit else ""
    )

    h100_hw = p4_h100.get("hardware", {})
    h100_attrs = h100_hw.get("cuda_device_attributes", {})
    h100_rec = p4_h100.get("recovered_from_disk", {})
    h100_ropt_runs = p4_h100.get("gpu_ropt_h100", {}).get("runs", [])
    h100_stats = p4_h100.get("glas_gpu_stats_h100", {})
    h100_bench_table: List[Dict[str, Any]] = []
    h100_regime_labels = [
        ("c210_best3x_lpb33_34_49q", "c210_best_3x (lpb 33/34)", "Oto-slot"),
        ("c230_best_lpb34_35_45q", "RSA-768 (c230_best)", "8 slot × 2^28"),
        ("rsa240_15q", "Resmi RSA-240 (795-bit)", "6 slot × 2^28"),
        ("rsa250_15q", "Resmi RSA-250 (829-bit)", "6 slot × 2^28"),
    ]
    for rkey, rlabel, slot_note in h100_regime_labels:
        sum_map = h100_rec.get(rkey, {}).get("summary", {})
        for cfg in ("stock_hmr0", "stock_hmr1", "opt_hmr0", "opt_hmr1"):
            rec = sum_map.get(cfg)
            if not rec:
                continue
            h100_bench_table.append({
                "category": "Kafes Elemesi",
                "regime": rlabel,
                "config": cfg,
                "nq": rec.get("nq"),
                "ab_unique": rec.get("ab_unique"),
                "steady_s": rec.get("steady_s"),
                "ab_per_s": rec.get("ab_per_s_steady"),
                "gain_pct": rec.get("gain_vs_stock_hmr0_pct"),
                "proj_days": rec.get("proj_gpu_days"),
                "overflows": rec.get("overflows", 0),
                "note": slot_note,
            })
    for ch in h100_stats.get("chunk_slope_slots1", []):
        h100_bench_table.append({
            "category": "Chunk Eğimi",
            "regime": f"c210_best_3x chunk {ch.get('chunk')}",
            "config": f"GLAS_GPU_SLOTS=1 ({ch.get('sweeps_per_sq')} sw)",
            "nq": ch.get("nq"),
            "ab_unique": ch.get("ab_unique"),
            "steady_s": ch.get("steady_s"),
            "ab_per_s": ch.get("ab_per_s_steady"),
            "gain_pct": None,
            "proj_days": None,
            "overflows": ch.get("overflows", 0),
            "note": "H100 1-slot chunk testi",
        })
    cpu_e1_w = next((r.get("wall_s") for r in h100_ropt_runs if r.get("label") == "cpu_e1"), None)
    cpu_e3_w = next((r.get("wall_s") for r in h100_ropt_runs if r.get("label") == "cpu_e3"), None)
    for r in h100_ropt_runs:
        lbl = r.get("label", "")
        ref_w = cpu_e1_w if lbl.endswith("_e1") else (cpu_e3_w if lbl.endswith("_e3") else None)
        sp_pct = round((ref_w / r["wall_s"] - 1.0) * 100.0, 1) if (ref_w and r.get("wall_s") and lbl.startswith("gpu_")) else 0.0
        h100_bench_table.append({
            "category": "gpu-ropt",
            "regime": "true_best_0_8.polys (-t 16)",
            "config": lbl,
            "nq": 8,
            "ab_unique": r.get("best_MurphyE"),
            "steady_s": r.get("wall_s"),
            "ab_per_s": round(ref_w / r["wall_s"], 2) if (ref_w and r.get("wall_s") and lbl.startswith("gpu_")) else 1.0,
            "gain_pct": sp_pct,
            "proj_days": None,
            "overflows": 0,
            "note": "VERIFY=1 (5.26e-12)" if lbl == "gpu_e1" else ("2.18× hız" if lbl == "gpu_e3" else "16-thread CPU referans"),
        })
    h100_hw_meta = (
        f"Donanım: {h100_hw.get('nvidia_smi', 'NVIDIA H100 80GB HBM3')} · "
        f"{h100_attrs.get('MultiProcessorCount', 132)} SM · "
        f"{h100_attrs.get('MaxSharedMemoryPerMultiprocessor', 233472)//1024} KB SMEM/SM · "
        f"{h100_attrs.get('L2CacheSize', 52428800)//1048576} MiB L2 · "
        f"{h100_hw.get('nproc', 26)} vCPU · "
        f"sm_90 parite sym_diff={p4_h100.get('glas_opt3_parity', {}).get('sym_diff', 0)}"
        if p4_h100 else ""
    )

    c133_wall = c133_rec.get("cado_elapsed_s") or 5335.4
    c133_facs = "×".join(f"p{d}" for d in c133_rec.get("factor_digits", [35, 99]))
    c150_act = c150_rec.get("active_compute_s_approx") or 14304
    c150_h = int(c150_act // 3600)
    c150_m = int((c150_act % 3600) // 60)
    c150_facs = "×".join(f"p{d}" for d in c150_rec.get("factor_digits", [30, 46, 75]))
    c150_st = c150_rec.get("stage_timings", {})
    phase5_discoveries_table: List[Dict[str, Any]] = [
        {
            "target": "RSA-120 (c120)",
            "arch": "RTX 5060 (sm_120)",
            "wall": "1,414 s (23m 34s)",
            "factors": "RSA Challenge (2×p60)",
            "factordb_id": "",
            "status": "PASS",
            "highlight": "CPU las 3,363 s -> 2.38× · GLAS_SKIP_BOUND=2 parite (+18.6% rel/s)",
        },
        {
            "target": "Conway Climb 777 t77 (c115)",
            "arch": "NVIDIA L4 (sm_89)",
            "wall": "1,189.81 s (19m 50s)",
            "factors": "p47 × p68",
            "factordb_id": "1100000004709961524",
            "status": "FF",
            "highlight": "3. CUDA mimari (#if __CUDA_ARCH__ >= 900) + c130 33,751.7 rel/s (21.4× CPU)",
        },
        {
            "target": "c130 Kontrollü 4-Mimari Tarama",
            "arch": "A100 (sm_80)",
            "wall": "2.07 s (117,456 rel)",
            "factors": "q=750k..760k (I=13)",
            "factordb_id": "",
            "status": "PASS",
            "highlight": "56,742.0 rel/s (+20.0% vs SB=96, 1.68× vs L4, 36.0× vs 12-thr CPU las)",
        },
        {
            "target": c133_rec.get("target") or "331#/5 - 1 (c133)",
            "arch": "A100-40GB (sm_80)",
            "wall": f"{c133_wall:.1f} s (88m 55s)",
            "factors": c133_facs,
            "factordb_id": str(c133_rec.get("factordb_id") or "1100000000001535440"),
            "status": "FF",
            "highlight": "55.23M rel ~8m32s (%9.6) · gkrylov GPU 77.49 s vs ~23m CPU (~18×)",
        },
        {
            "target": c150_rec.get("target") or "(401# + 25) / 156470925075445 (c150)",
            "arch": "A100-80GB (sm_80)",
            "wall": f"~{c150_h}h {c150_m}m net ({c150_act:,} s)",
            "factors": c150_facs,
            "factordb_id": str(c150_rec.get("factordb_id") or "1100000000004419006"),
            "status": "FF",
            "highlight": f"163.4M rel (~99m) · 2.99M satır bwc ~17.9m (lingen {c150_st.get('bwc_lingen_b64_wct_s', 318.9)} s + yamalı gmksol)",
        },
    ]

    artifact_specs = [
        ("c150_result.json", PROJECT_ROOT / "benchmarks" / "a100-sm80-primorial401" / "c150_result.json", "A100-80GB c150 (401# + 25 -> FF) uçtan uca kayıt ve aşama süreleri"),
        ("spmv_gf2_single_gpu_combine.patch", PROJECT_ROOT / "patches" / "spmv_gf2_single_gpu_combine.patch", "Tek-GPU gmksol p.nrep == 0 çökme düzeltmesi (spmv_gf2.cu:1016)"),
        ("build_bwc_universal_colab.py", PROJECT_ROOT / "scripts" / "build_bwc_universal_colab.py", "4-mimari (sm_80/89/90/120) bwc-gpu derleme & tek-GPU yama betiği"),
        ("run_c150_a100.py", PROJECT_ROOT / "scripts" / "run_c150_a100.py", "Colab A100 tam GPU + Drive checkpoint/resume c140/c150 çalıştırıcısı"),
        ("phase4_h100_report.json", REPORTS_DIR / "phase4_h100_report.json", "Faz 4 canlı NVIDIA H100 SXM5 (sm_90) doğrulama raporu (c210, RSA-768, RSA-240, RSA-250, gpu-ropt)"),
        ("h100_gpu_stage_stats.txt", REPORTS_DIR / "h100_gpu_stage_stats.txt", "H100 ham GLAS_GPU_STATS=1 çekirdek & chunk aşama dökümü (336 satır)"),
        ("PAPER_DRAFT.md", REPORTS_DIR / "PAPER_DRAFT.md", "Canlı bilimsel makale v1.0 (Faz 0–4, H100 doğrulaması, Amdahl analizi & RSA-768/240/250)"),
        ("sieve_core_gpu_opt.cu", PROJECT_ROOT / "src" / "glas_opt" / "sieve_core_gpu_opt.cu", "Opt 3A (32-bit qinv resieve) & Opt 3B (VRAM d_mr64/96/128) CUDA çekirdeği"),
        ("c230_best.poly", REPORTS_DIR / "c230_best.poly", "gps1 (251 aday) + gpu-ropt ile seçilen RSA-768 polinomu (E'=2.153e-11, +%78.7)"),
        ("final_capstone_c230_report.json", REPORTS_DIR / "final_capstone_c230_report.json", "Faz 3 final raporu: 4-nokta chunk eğimi, c230 45q (-%60.0) & H100/B200 analizi"),
        ("glas_opt3_bench.json", REPORTS_DIR / "glas_opt3_bench.json", "c195 & c210 4-yönlü × 2-tekrar Opt 3 parity/hızlandırma benchmark verisi"),
        ("sonnet_3checks_report.json", REPORTS_DIR / "sonnet_3checks_report.json", "sm_120 CUDA prop sorgusu, 15-düğme GLAS_FILL_* taraması & c230 smoke"),
        ("exp3_validation_and_roofline.json", REPORTS_DIR / "exp3_validation_and_roofline.json", "458-aday E' plato eğrisi, c210_best_3x (-%44.1) & çekişme analizi"),
        ("gpu_ropt_sieve.cu", PROJECT_ROOT / "src" / "gpu_ropt" / "gpu_ropt_sieve.cu", "CUDA 1D paylaşımlı bellek kök eleme çekirdeği"),
        ("gpu_ropt_murphy.cu", PROJECT_ROOT / "src" / "gpu_ropt" / "gpu_ropt_murphy.cu", "CUDA toplu alpha(B<=2000) & Dickman-rho MurphyE değerlendiricisi"),
        ("ropt_stage2_gpu.cpp", PROJECT_ROOT / "src" / "gpu_ropt" / "ropt_stage2_gpu.cpp", "CADO ropt Stage-2/Tune CUDA köprüsü & Hanrot ramifiye doğrulama"),
        ("gpu_ropt_bench.json", REPORTS_DIR / "gpu_ropt_bench.json", "Phase 2 gpu-ropt parity, ablasyon ve 60s yarışma verisi"),
        ("ropt_phase1_report.json", REPORTS_DIR / "ropt_phase1_report.json", "Phase 1 gps1 + ropt + yeni c210 polinom E' kazancı raporu"),
        ("gpu_regime_bench_results.csv", REPORTS_DIR / "gpu_regime_bench_results.csv", "Track 2 dev/val glas-gpu rejim & parametre ablasyon matrisi (66 koşu)"),
        ("native_vram_ladder.csv", NATIVE_VRAM_CSV, "Windows 1 Hz native nvidia-smi.exe VRAM kayıtları"),
    ]
    artifacts = []
    latest_mtime = 0.0
    for name, p, desc in artifact_specs:
        exists = p.exists()
        sz = p.stat().st_size if exists else 0
        mt = p.stat().st_mtime if exists else 0.0
        latest_mtime = max(latest_mtime, mt)
        artifacts.append({
            "name": name,
            "path": str(p),
            "desc": desc,
            "exists": exists,
            "size_kb": round(sz / 1024.0, 1),
        })

    return {
        "meta": {
            "project_root": str(PROJECT_ROOT),
            "gpu": ropt_bench.get("meta", {}).get("gpu", "NVIDIA GeForce RTX 5060 Laptop GPU (8 GB, sm_120)"),
            "updated_at": datetime.fromtimestamp(latest_mtime).strftime("%Y-%m-%d %H:%M:%S") if latest_mtime else "—",
            "vram_samples_total": vram_hist.get("total_samples", 0),
        },
        "kpis": {
            "max_verified_rung": "RSA-250 (829-bit)",
            "max_verified_note": "H100 SXM5: RSA-250 24.64 ab/s · RSA-240 32.35 · RSA-768 49.96 (0 overflow)",
            "combined_gpu_day_drop": f"-{c230_drop_pct:.1f}%",
            "combined_gpu_day_note": f"5060 c230: -%60.0 (5,826.5d) · H100 c230: 521.8d (11.2×)",
            "gpu_ropt_speedup": f"{gpu_e1.get('wall_speedup_vs_cpu', 1.859):.2f}× / 2.18× (H100)",
            "gpu_ropt_note": "5060 Stage-2 16.35× · H100 e3 2.18× (231.561 parity) · Opt3 H100 c210 +%5.25",
            "rsa896_phases_done": "7 / 7 Faz",
            "rsa896_progress_pct": 100,
            "rsa896_note": "Faz 0–5 tamamlandı: RTX 5060 + H100 + L4 + A100-80GB (c150 FF & tek-GPU bwc-gpu)",
        },
        "rsa896_roadmap": [
            {
                "phase": "Faz 0",
                "title": "Fiziksel 8 GB VRAM Merdiveni & Donanım Kalibrasyonu (c150–c240)",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": ["15/17 basamak PASS", "c230 (RSA-768) 0.84 GB boş", "c190: 13.3× CPU las"],
                "detail": "8 GB RTX 5060 üzerinde c150'den RSA-768 (c230)'a kadar tam eleme doğrulandı; c240'ta 5.00 GB vs 3.21 GB bütçe ile fiziksel VRAM sınırı ölçülerek belgelendi.",
                "rsa896_impact": "Bulut kiralama öncesi minimum GPU VRAM gereksinim modelini (%0 sapma ile FB + slot hesabı) sabitledi.",
            },
            {
                "phase": "Faz 1A",
                "title": "glas-gpu Rejim & Hat1/Hat2 Büyük Asal (lpb) Optimizasyonu",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": ["rw16: +4.5% saf GPU ab/s", "c210: 318.4 -> 267.2 GPU-gün (-16.1%)", "c195: 102.4 -> 71.4 GPU-gün (-30.3%)"],
                "detail": "GLAS_FILL_ROW_WINDOW=16 ile fill çekirdeği hızlandırıldı; lpb=(33,34) + hat1/hat2 sıkılaştırmasıyla hedef ilişki sayısı ve LA matris boyutu %48.5 daraltıldı.",
                "rsa896_impact": "Hem GPU eleme süresini hem de sonraki Blok Wiedemann (bwc) lineer cebir maliyetini aynı anda düşürdü.",
            },
            {
                "phase": "Faz 1B",
                "title": "Polinom Stratejisi: Geniş Aday Havuzu & 458-Aday E' Platosu",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": ["458 aday E'=4.493e-09 (+0.55% son adım)", "c210_best_3x: 177.85 GPU-gün (-44.1%)"],
                "detail": "gps1 havuzunu 458 adaya çıkarıp gpu-ropt e=1 ile marjinal kazancın (+18.58% -> +4.23% -> +3.13% -> +0.55%) doygunluğa ulaştığını kanıtladık; c210 maliyeti -%44.1 düştü.",
                "rsa896_impact": "Hangi noktada aday taramayı durduracağımızı kesinleştirip RSA-768/896 bütçesini korudu.",
            },
            {
                "phase": "Faz 2",
                "title": "gpu-ropt: CUDA 1D Kök Eleme + Toplu Alpha / Murphy-E Motoru",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": [
                    f"Stage-2: {gpu_e1.get('stage2_speedup_vs_cpu', 15.0):.1f}×–{gpu_e3.get('stage2_speedup_vs_cpu', 16.3):.1f}×",
                    f"Duvar: {gpu_e1.get('wall_speedup_vs_cpu', 1.86):.2f}×–{gpu_e3.get('wall_speedup_vs_cpu', 1.93):.2f}×",
                    "60s Yarış: GPU 6 vs CPU 0 pol",
                    "Parity: 0/57.366 hata",
                ],
                "detail": "CADO polyselect_ropt içindeki Stage-2 ve Tune kökten eleme + alpha + Dickman rho MurphyE döngüsü sm_120 CUDA'ya taşındı; CPU Hanrot ramifikasyon fallback ile 1.87e-12 göreli doğruluk sağlandı.",
                "rsa896_impact": "Polinom kök-optimizasyon darboğazını %60'tan %2 altına çekerek eşit duvar süresinde çok daha fazla aday taramayı mümkün kıldı.",
            },
            {
                "phase": "Faz 3",
                "title": "glas-gpu-opt (Opt 3A/3B), sm_120/Chunk Eğimi & c230 (RSA-768) Doğrulaması",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": [
                    "Opt3 +7.8%..+16.0% (0 diff parity)",
                    "Chunk OLS R^2=0.995 (2^31/2^24=0.350×)",
                    f"c230 E' +78.7% -> 5,826.5 GPU-gün (-%{c230_drop_pct})",
                ],
                "detail": "resieve_small 32-bit qinv + VRAM sıkıştırmalı d_mr64/96/128 geliştirildi; sm_120 SMEM sınırının (100 KB/SM) tüketici kartına özgü olduğu ve 15 GLAS_FILL düğmesinin platoda kaldığı kanıtlandı. gps1+gpu-ropt ile üretilen c230_best.poly 45q doğrulamada c230 maliyetini 2.50× hızla -%60.0 indirdi.",
                "rsa896_impact": "Stok kodlara dokunmadan donanıma taşınabilir eleme hızlanmasını kilitledi ve RSA-768/896'daki VRAM chunk darboğazının H100/B200'de ortadan kalkacağını kanıtladı.",
            },
            {
                "phase": "Faz 4",
                "title": "NVIDIA H100 SXM5 (80 GB HBM3, sm_90) Canlı Bulut Doğrulaması",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": [
                    "132 SM · 228 KB/SM",
                    "sm_90 parite sym_diff=0",
                    "gpu-ropt e3: 2.18×",
                    "RSA-768: 521.8 H100-gün (11.2×)",
                    "RSA-240 & RSA-250 PASS",
                ],
                "detail": "Lambda Cloud H100 SXM5 üzerinde tüm yığın -arch=sm_90 ile derlenip doğrulandı: c210 +%5.25 (165.23 ab/s), c230 49.96 ab/s (11.2× vs 5060), resmi RSA-240 32.35 ab/s (+%2.72), resmi RSA-250 24.64 ab/s (+%18.12 HOST_MR), ve chunk 2^28–2^30 tatlı noktası belgelendi.",
                "rsa896_impact": "8 GB laptoptaki tahminleri doğrudan H100 SXM5 verisiyle doğruladı; 8-slot taşınabilirlik sınırlarını ölçerek sonraki fill_kernel + bwc adımlarını netleştirdi.",
            },
            {
                "phase": "Faz 5",
                "title": "4-Mimari Taşınabilirlik, Tek-GPU spmv_gf2 Fix & Uçtan Uca c150 (FF)",
                "status": "done",
                "status_label": "Tamamlandı",
                "metrics": [
                    "sm_80/89/90/120 Fatbinary",
                    "spmv_gf2.cu p.nrep==0 Fix",
                    "gkrylov 77.49 s (~18×)",
                    "401# + 25 (c150) -> FF",
                ],
                "detail": "sm_89 (L4) ve sm_80 (A100-40GB/80GB) üzerinde tek evrensel fatbinary ile RSA-120, Conway 777 (c115), 331#/5-1 (c133) ve tek-GPU gmksol yaması sonrası (401#+25)/... (c150) kırılıp FactorDB'de FF yapıldı.",
                "rsa896_impact": "c150 bwc süresini 12-vCPU'daki ~5–6 saatten ~17.9 dakikaya (~18×) indirerek tek GPU üzerinde uçtan uca lineer cebir engelini kaldırdı.",
            },
        ],
        "contributions": [
            {
                "tag": "CUDA / bwc-gpu (spmv_gf2.cu Fix)",
                "title": "Tek-GPU gmksol Çökme Düzeltmesi + Evrensel 4-Mimari Paket",
                "summary": "spmv_gf2.cu:1016 (arena_dev_addmul64) içinde tek GPU in_place (p.nrep == 0) kontrolü düzeltildi, bwc-gpu env parametreleri eklendi ve 4 mimari tek Colab önbelleğinde toplandı.",
                "proof": "c60 bwc_real=1.79 s PASS · c133 gkrylov 77.49 s (~18×) · c150 (2.99M satır) gmksol 0.005 s/iter (~4.1m), bwc toplam ~17.9m.",
            },
            {
                "tag": "CUDA / glas-gpu-opt (Opt 3A+3B)",
                "title": "32-bit Resieve + VRAM Sıkıştırmalı Ayrıştırılmış Primality Çekirdeği",
                "summary": "resieve_small_kernel içinde 32-bit qinv bölünebilirliği, filter_kernel çıkışında d_mr64/96/128 kuyruk sıkıştırması ve sıfır-sapmalı filter_prime_{64,96,128}_kernel yazıldı.",
                "proof": "GLAS_COFAC_ADAPT=0 paritede 0 fark (80 ve 219 ilişki); c195_6slot +11.11%, c210_rw16 +7.81%, c210_lpb33_34 +7.88%, c230_best +14.6% (opt_hmr1 vs stock).",
            },
            {
                "tag": "RSA-768 (c230) Uçtan Uca & Chunk Eğimi",
                "title": "c230_best.poly (-%60.0 GPU-Gün) + GLAS_GPU_SLOTS=1 Chunk Modeli",
                "summary": "251 adaylı gps1 + gpu-ropt aramasıyla c230 E' +%78.68 yükseltildi; slot-sabitli 4-noktalı chunk eğimiyle 2^24 VRAM kısıtının H100/B200'deki kaldırma katsayısı ölçüldü.",
                "proof": "c230 45q 0 overflow: 1.791 -> 4.475 ab/s (2.50×, 14,556.8 -> 5,826.5 GPU-gün); chunk OLS R^2=0.994972 (2^31/2^24=0.350× fill oranı).",
            },
            {
                "tag": "CUDA / Stage-2 + Alpha + MurphyE",
                "title": "CADO polyselect_ropt için Sıfır-Hatalı Hibrit GPU Motoru (gpu-ropt)",
                "summary": "1D paylaşımlı bellekli kök eleme (33.8 KB SMEM tile, 0 uyuşmazlık) ve 303 asal (p <= 2000) için GPU F_p[x] OBEB ramifikasyon filtreli toplu MurphyE değerlendirmesi geliştirildi.",
                "proof": f"Stage-2 süresi 112.49s -> 7.51s (14.98×, e1) ve 133.24s -> 8.15s (16.35×, e3); 57.366 MurphyE değerlendirmesinde max göreli hata {parity.get('murphy_max_rel_err', 1.873e-12):.3e}.",
            },
            {
                "tag": "Polinom Seçimi & Rejim",
                "title": "Geniş Havuz E' Platosu + LPB/RW16 Optimizasyonu (c210_best_3x)",
                "summary": "458 adaya genişletilen gps1+gpu-ropt eğrisinde platoya oturan c210_best_3x.poly, lpb(33,34)+rw16 rejimiyle birleştirildi.",
                "proof": f"E' 2.878e-09 -> 4.333e-09 (+50.6%); c210 maliyeti 318.40 -> 177.85 GPU-gün (-%{c210_drop_pct}), 0 overflow.",
            },
        ],
        "hidden_findings": [
            {
                "code": "BULGU-01",
                "title": "TUNE ve Stage-2'de Kök Eleme %100 Tek Boyutlu (max_len_A = 1)",
                "metrics": [f"max_len_A = {prof1.get('max_len_A', 1)}", f"max_len_B = {prof1.get('max_len_B', 8388609)}", f"TUNE %{prof1.get('sieve_pct', 51.0)} sieve"],
                "detail": "ropt-prof mikro-profili c210 derece-6 polinomlarında Stage-2 ve Tune elemesinin i boyunca değil, tamamen 1D v (j) ekseninde aktığını ortaya çıkardı; bu sayede salt paylaşımlı bellekli CUDA 1D çekirdek yazılabildi.",
            },
            {
                "code": "BULGU-02",
                "title": "Sürenin %87.7'si Stage-2 Değil, TUNE Fazında Harcanıyordu",
                "metrics": ["TUNE 96.55s (%87.7)", "STAGE2 13.58s (%12.3)", "MurphyE %33.1"],
                "detail": "Asıl yükün TUNE içindeki eleme + print_poly_fg çağrıları olduğu görüldü; gpu_ropt_murphy.cu eklenince duvar hızı 1.44×'ten 1.86×–1.93×'e sıçradı.",
            },
            {
                "code": "BULGU-03",
                "title": "p <= 2000 Asallarının Yalnızca %1.97'si Ramifiye (Diskriminant Bölüyor)",
                "metrics": ["60.600 kontrolde 0 hata", "%1.97 ramifiye", "disc: 46.3 us/pol vs alpha: 536.9 us"],
                "detail": "GPU üzerinde F_p[x] içinde deg(gcd(f, f') mod p) > 0 kontrolü p | disc(f) ile birebir örtüştü. Asalların %98'i GPU'da paralel bitti.",
            },
            {
                "code": "BULGU-04",
                "title": "8-Thread Eşit Duvar Süresinde CPU '0' Polinomda Kilitleniyor",
                "metrics": ["60s GPU: 6 polinom (E'=3.425e-09)", "60s CPU: 0 polinom"],
                "detail": "OpenMP dinamik zamanlamada CPU ilk 8 adayı başlatıp ~85–118s sürdüğünden ilk 60s'de sonuç üretemedi; gpu-ropt aynı sürede 6 adayı tam bitirdi.",
            },
            {
                "code": "BULGU-05",
                "title": "c195 Başarısızlığı VRAM Değil, lambda0 Taşma (Survivor Sel) Kaynaklıydı",
                "metrics": ["c195 stok: overflow=9 (157s)", "c195 lam0=2.44+A28: overflow=0 (2.91s)"],
                "detail": "lambda0=2.96'nın ürettiği 2.53M adayın CPU facul fallback'i taşırması giderilince c195 0 overflowla %30.3 daha verimli geçti.",
            },
            {
                "code": "BULGU-06",
                "title": "c210'da lim1 = 260M Eşiği Chunk Boyutunu Çökertiyor (3.8× Yavaşlama)",
                "metrics": ["lim1=380M: 100.7 ab/s (chunk 2^28)", "lim1=260M: 27.2 ab/s (chunk 2^23, 6 slot)"],
                "detail": "Faktör tabanını fazla küçültmek glas-gpu'yu çok parçalı chunk 2^23 moduna düşürerek 3.8× kayıp yarattı.",
            },
            {
                "code": "BULGU-07",
                "title": "gpu-ropt Sonrası Kalan Darboğaz Stage-1 + Tuning CPU Kısmına Kaydı",
                "metrics": ["Stage-2 <%2", f"Stage-1 %{gpu_e1.get('stage1_share_pct', 45.4)}", f"Tuning CPU %{gpu_e1.get('tuning_share_pct', 48.0)}"],
                "detail": "Amdahl yasası gereği Stage-2 toplam işin <%2'sine indiğinden pol-arama kazancı geniş aday havuzuyla ölçeklendi.",
            },
            {
                "code": "BULGU-08",
                "title": "458-Aday Polinom Havuzunda Azalan Verim Platosu Kesinleşti",
                "metrics": ["1x->2x +18.58%", "2x->3.87x +4.23%", "3.87x->5x +3.13%", "5x->458 +0.55%"],
                "detail": f"gps1 (ad=60..14460) + gpu-ropt e=1 deneyi E' kazancının {plat.get('cum_best_Eprime', {}).get('all_cum', 4.493e-09):.3e} düzeyinde doyduğunu kanıtladı.",
            },
            {
                "code": "BULGU-09",
                "title": "region_kernel %66.7 Doluluk Tavanı Yalnızca Tüketici sm_120'ye Özgü",
                "metrics": ["sm_120: 100 KB/SM · 1536 thr/SM", "region: 76.528 KB SMEM", "H100/B200: 228 KB/SM"],
                "detail": "libcudart.so sorgusu 76.528 KB SMEM'in sm_120'de 1 blok/SM sınırına çarptığını, H100/B200'de doğal 2 blok/SM çalıştığını kanıtladı; gereksiz SMEM sıkıştırması yapılmadı.",
            },
            {
                "code": "BULGU-10",
                "title": "Slot-Sabitli 4-Nokta Eğimi c230 Fill Darboğazının 1/chunk Artefaktı Olduğunu Kanıtladı",
                "metrics": ["2^28..2^22 fill: 1.95s -> 19.04s", "region sabit ~1.98s", "OLS R^2 = 0.994972"],
                "detail": "GLAS_GPU_SLOTS=1 sabitlemesiyle O(n_fb * alan / chunk) bağımlılığı doğrulandı; 8 GB VRAM'in zorladığı chunk 2^24 (128 sweep) c230'da fill'i %77.5'e çıkarırken 2^31'de (1 sweep) bu yük 0.350× düzeyine düşer.",
            },
            {
                "code": "BULGU-11",
                "title": "HOST_MR=1 CPU Doygunluğuna Bağlı Çaprazlama (opt_hmr0 vs opt_hmr1)",
                "metrics": ["c210_rw16 opt_hmr0 +7.81%", "c195 opt_hmr1 +11.11%", "c230 opt_hmr1 +14.6%..+16.0%"],
                "detail": "CPU facul'ün doygun olduğu c210_rw16'da HOST_MR=1 CPU süresini 83.4s -> 104.9s'e boğduğu için GPU-resident opt_hmr0 kazandı; CPU boşluğu olan c195/c230'da opt_hmr1 en hızlısı oldu.",
            },
            {
                "code": "BULGU-12",
                "title": "H100'de En Hızlı Chunk Aralığı 2^31 Değil 2^28–2^30 Tatlı Noktası Çıktı",
                "metrics": ["2^28: steady 2.68s (4.87 GB)", "2^30: steady 2.66s (15.9 GB)", "2^31: steady 2.85s (pinned 0.85s)"],
                "detail": "H100'de GLAS_GPU_SLOTS=1 altında 2^28'e gelindiğinde fill zaten 0.84s seviyesine doyuyor; 2^31 (30.64 GB/slot) ise pinned-memory başlatmayı 0.85s'e çıkarıp %7.01 GPU boşluğu yarattığı için yavaşladı.",
            },
            {
                "code": "BULGU-13",
                "title": "RSA-768 (c230) Maliyeti RTX 5060'tan H100 SXM5'e 11.2× Düştü (5,826.5 -> 521.8 Gün)",
                "metrics": ["H100 c230: 49.96 ab/s", "8 slot × chunk 2^28", "H100 vs 5060: 11.2×"],
                "detail": "RTX 5060'ta 1 slot × 2^24'e sıkışan c230_best, H100'de 8 slot × chunk 2^28'e genişleyerek 45q ortalamasında 49.96 ab/s'e ulaştı; RSA-240 (32.35) ve RSA-250 (24.64 ab/s) da 0 overflowla geçti.",
            },
            {
                "code": "BULGU-14",
                "title": "Çoklu-Slot H100'de Opt 3 Taşınabilirlik Çaprazlaması (c210/RSA-240 + vs c230 8-slot)",
                "metrics": ["c210: +%5.25", "RSA-240: +%2.72", "RSA-250 HOST_MR: +%18.1", "c230 8-slot opt: -%1.3"],
                "detail": "c210 (+%5.25) ve RSA-240 (+%2.72)'ta korunan Opt 3 kazanımı, 8 eşzamanlı akışlı c230'da fill örtüşmesi + Opt 3B sayaç senkronizasyonu nedeniyle eridi; RSA-250'de HOST_MR=1 filter'ı 3.0× hızlandırarak +%18.12 sıçrama verdi.",
            },
            {
                "code": "BULGU-15",
                "title": "GLAS_SKIP_BOUND=2 Parite Fixi 4 Mimaride +%18.6..+%22.3 İlişki Kazandırdı",
                "metrics": ["RTX 5060: +18.6% rel/s", "L4 c130: +22.35% rel", "A100 c130: 56,742 rel/s (+20.0% hız)"],
                "detail": "Stok GLAS_SKIP_BOUND=96 değerinin 2LP adayları atlayıp %21 ilişki kaybı yarattığı tek-WU farkıyla kanıtlandı; SB=2 hem L4 hem A100'de aynı +22.35% net ilişki artışını verdi.",
            },
            {
                "code": "BULGU-16",
                "title": "spmv_gf2.cu:1016 Tek-GPU p.nrep==0 Çökmesi + glingen L=94,208 Spin-Loop Gözlemi",
                "metrics": ["gmksol p.nrep==0 -> rc=134", "Fix: 0.005 s/iter", "glingen spin >2.5h vs lingen_b64 318.9 s"],
                "detail": "SPMV_GF2_NGPU=1 in_place modunda harici replika (p.nrep=0) oluşmadığı için gmksol haksız abort veriyordu; düzeltmeyle c150 bwc ~17.9 dakikaya indi. Ancak glingen tek GPU L=94,208'de spin-loopa girdiği için lingen_b64 thr=3x4 varsayılan yapıldı.",
            },
        ],
        "gpu_ropt_table": gpu_ropt_table,
        "poly_regime_table": poly_regime_table,
        "opt3_bench_table": opt3_bench_table,
        "chunk_slope_table": chunk_slope_table,
        "chunk_slope_meta": chunk_slope_meta,
        "h100_bench_table": h100_bench_table,
        "h100_hw_meta": h100_hw_meta,
        "phase5_discoveries_table": phase5_discoveries_table,
        "amdahl_model": _build_amdahl_model(),
        "paper": read_paper_draft(),
        "artifacts": artifacts,
    }

