#!/usr/bin/env python3
"""Phase 4 H100 / H200 Cloud Verification Suite for GNFS GPU Lab.

Runs hardware introspection, gpu-ropt parity + speed benchmarks,
glas-gpu vs glas-gpu-opt deterministic parity, GLAS_GPU_SLOTS=1
chunk slope up to 2^31 (1 sweep/sq), c210/c230 4-way x 2-rep interleaved
benchmarks, official rsa240/rsa250 benchmarks, and optional ncu profiling.
Flushes results to phase4_h100_report.json after each phase.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------- Prime & Parsing Helpers ----------------
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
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


def prime_range_for_count(q0_start: int, count: int) -> Tuple[int, int]:
    """Return [q0, q1) containing exactly `count` primes >= q0_start."""
    primes: List[int] = []
    cur = q0_start if q0_start % 2 == 1 else q0_start + 1
    while len(primes) < count:
        if is_prime(cur):
            primes.append(cur)
        cur += 2
    return q0_start, primes[-1] + 1


def parse_glas_run(out_path: Path, stderr_text: str) -> Dict[str, Any]:
    """Parse # Phases / # Total / # GPU lines from .rels out_path + stderr."""
    text = out_path.read_text(encoding="utf-8", errors="replace") if out_path.exists() else ""
    combined = text + "\n" + stderr_text

    m_ph = (
        re.search(
            r"#\s*Phases:\s*wall\s+([\d.]+)s,\s*startup\s+([\d.]+)s,\s*steady\s+([\d.]+)s,\s*tail\s+([\d.]+)s,\s*gpu\s+([\d.]+)s",
            combined,
        )
        or re.search(
            r"#\s*Phases:\s*([\d.]+)\s*s startup,\s*([\d.]+)\s*s steady,\s*([\d.]+)\s*s tail,\s*(\d+)\s*special-q",
            combined,
        )
    )
    m_tot = (
        re.search(r"#\s*Total\s+(\d+)\s+unique relations.*?\(([\d.]+)s", combined)
        or re.search(r"#\s*Total\s+(\d+)\s+reports.*?in\s+([\d.]+)\s+elapsed", combined)
    )
    m_ab = re.search(r"(\d+)\s+unique\s+\(a,b\)\s+pairs", combined)
    m_ov = re.search(r"(\d+)\s+bucket overflows?", combined)
    m_thr = re.search(r"#\s*Thread seconds:\s*([\d.]+)\s*sieve,\s*([\d.]+)\s*process", combined)
    m_gpu = (
        re.search(
            r"#\s*GPU(?:\s+stages)?:\s*transform\s+([\d.]+)s,\s*fill\s+([\d.]+)s,\s*region\s+([\d.]+)s,\s*tiny\s+([\d.]+)s,\s*resieve_s\s+([\d.]+)s,\s*filter\s+([\d.]+)s,\s*ecm\s+([\d.]+)s",
            combined,
        )
    )
    m_fill = re.search(r"#\s*GPU fill:\s*([\d.]+)\s*s", combined)
    m_reg = re.search(r"#\s*GPU region:\s*([\d.]+)\s*s", combined)
    m_rs = re.search(r"#\s*GPU resieve_s:\s*([\d.]+)\s*s", combined)
    m_flt = re.search(r"#\s*GPU filter:\s*([\d.]+)\s*s", combined)
    m_span = re.search(r"#\s*GPU chunk span\s+([\d.]+)\s*s", combined)
    m_nq = re.search(r"#\s*(\d+)\s+special-q", combined)
    slots_line = ""
    for line in combined.splitlines():
        if line.startswith("# GPU slots:"):
            slots_line = line.strip()
            break

    if m_ph and len(m_ph.groups()) == 5:
        wall_s = float(m_ph.group(1))
        startup_s = float(m_ph.group(2))
        steady_s = float(m_ph.group(3))
        tail_s = float(m_ph.group(4))
        gpu_span_s = float(m_ph.group(5))
    elif m_ph:
        startup_s = float(m_ph.group(1))
        steady_s = float(m_ph.group(2))
        tail_s = float(m_ph.group(3))
        wall_s = float(m_tot.group(2)) if m_tot else round(startup_s + steady_s + tail_s, 3)
        gpu_span_s = float(m_span.group(1)) if m_span else None
    else:
        wall_s = float(m_tot.group(2)) if m_tot else None
        startup_s = steady_s = tail_s = None
        gpu_span_s = float(m_span.group(1)) if m_span else None

    # Parse actual relations lines (ignoring # comments) for exact parity
    rel_pairs = set()
    if out_path.exists():
        for ln in text.splitlines():
            if not ln or ln.startswith("#"):
                continue
            ab_part = ln.split(":", 1)[0].strip()
            rel_pairs.add(ab_part)

    ab_unique = int(m_ab.group(1)) if m_ab else (len(rel_pairs) if rel_pairs else (int(m_tot.group(1)) if m_tot else 0))
    nq = int(m_nq.group(1)) if m_nq else None
    ab_per_s = (ab_unique / steady_s) if (steady_s and steady_s > 0) else 0.0

    return {
        "nq": nq,
        "ab_unique": ab_unique,
        "rel_lines_count": len(rel_pairs),
        "overflows": int(m_ov.group(1)) if m_ov else 0,
        "wall_s": wall_s,
        "startup_s": startup_s,
        "steady_s": steady_s,
        "tail_s": tail_s,
        "gpu_span_s": gpu_span_s,
        "ab_per_s_steady": round(ab_per_s, 4),
        "thr_sieve_s": float(m_thr.group(1)) if m_thr else None,
        "thr_process_s": float(m_thr.group(2)) if m_thr else None,
        "transform_s": float(m_gpu.group(1)) if m_gpu else None,
        "fill_s": float(m_gpu.group(2)) if m_gpu else (float(m_fill.group(1)) if m_fill else None),
        "region_s": float(m_gpu.group(3)) if m_gpu else (float(m_reg.group(1)) if m_reg else None),
        "tiny_s": float(m_gpu.group(4)) if m_gpu else None,
        "resieve_s": float(m_gpu.group(5)) if m_gpu else (float(m_rs.group(1)) if m_rs else None),
        "filter_s": float(m_gpu.group(6)) if m_gpu else (float(m_flt.group(1)) if m_flt else None),
        "ecm_s": float(m_gpu.group(7)) if m_gpu else None,
        "slots_line": slots_line,
        "_rel_pairs": rel_pairs,
    }


def run_cmd(cmd: List[str], env_extra: Optional[Dict[str, str]] = None, cwd: Optional[Path] = None, timeout: int = 900) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


# ---------------- Hardware Introspection ----------------
def probe_hardware() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "nproc": os.cpu_count(),
    }
    try:
        smi = run_cmd([
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
            "--format=csv,noheader",
        ])
        info["nvidia_smi"] = smi.stdout.strip()
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)

    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        m_mem = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
        if m_mem:
            info["host_ram_gib"] = round(int(m_mem.group(1)) / (1024 * 1024), 2)
    except Exception:
        pass

    # Query cudaDeviceGetAttribute directly via libcudart.so (ABI-safe across CUDA versions)
    try:
        lib = None
        for cand in [
            "/usr/local/cuda/lib64/libcudart.so",
            *glob.glob("/usr/local/cuda/lib64/libcudart.so.*"),
            *glob.glob("/usr/lib/x86_64-linux-gnu/libcudart.so*"),
        ]:
            if os.path.exists(cand):
                lib = ctypes.CDLL(cand)
                break
        if lib is not None:
            lib.cudaDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            lib.cudaDeviceGetAttribute.restype = ctypes.c_int
            lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            lib.cudaMemGetInfo.restype = ctypes.c_int

            attrs = {
                "MaxThreadsPerBlock": 1,
                "MaxSharedMemoryPerBlock": 8,
                "ClockRate_kHz": 13,
                "MultiProcessorCount": 16,
                "GlobalMemoryBusWidth_bits": 37,
                "L2CacheSize": 38,
                "MaxThreadsPerMultiProcessor": 39,
                "ComputeCapabilityMajor": 75,
                "ComputeCapabilityMinor": 76,
                "MaxSharedMemoryPerMultiprocessor": 81,
                "MaxRegistersPerMultiprocessor": 82,
                "MaxSharedMemoryPerBlockOptin": 97,
                "ReservedSharedMemoryPerBlock": 111,
                "MaxBlocksPerMultiprocessor": 106,
            }
            cuda_props: Dict[str, Any] = {}
            val = ctypes.c_int(0)
            for k, code in attrs.items():
                if lib.cudaDeviceGetAttribute(ctypes.byref(val), code, 0) == 0:
                    cuda_props[k] = val.value
            free_b, tot_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
            if lib.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b)) == 0:
                cuda_props["VRAM_free_GiB"] = round(free_b.value / (1024**3), 3)
                cuda_props["VRAM_total_GiB"] = round(tot_b.value / (1024**3), 3)
            smem_sm = cuda_props.get("MaxSharedMemoryPerMultiprocessor", 0)
            cuda_props["region_kernel_76528B_blocks_per_sm"] = smem_sm // 76528 if smem_sm else None
            info["cuda_device_attributes"] = cuda_props
    except Exception as exc:
        info["cuda_probe_error"] = str(exc)
    return info


# ---------------- Phase 4 Tests ----------------
def run_gpu_ropt_bench(workdir: Path, repo: Path, build: Path, nthreads: int) -> Dict[str, Any]:
    cpu_ropt = build / "polyselect" / "polyselect_ropt"
    gpu_ropt = repo / "gpu-siever" / "gpu-ropt"
    polys = workdir / "polys" / "true_best_0_8.polys"
    n_file = workdir / "results" / "c210_n.txt"
    n_line = next((l for l in (workdir / "polys" / "c210_best_3x.poly").read_text().splitlines() if l.startswith("n:")), "")
    n_file.write_text(n_line + "\n", encoding="utf-8")

    out: Dict[str, Any] = {"threads": nthreads, "runs": []}
    for eff in (1, 3):
        for label, exe, extra_env in [
            (f"cpu_e{eff}", cpu_ropt, {}),
            (f"gpu_e{eff}", gpu_ropt, {"GPU_ROPT_VERIFY": "1"} if eff == 1 else {}),
        ]:
            t0 = time.perf_counter()
            res = run_cmd(
                [
                    str(exe),
                    "-inputpolys", str(polys),
                    "-t", str(nthreads),
                    "-ropteffort", str(eff),
                    "-area", "5.9e17",
                    "-Bf", "34360000000",
                    "-Bg", "17180000000",
                ],
                env_extra=extra_env,
                timeout=600,
            )
            wall = round(time.perf_counter() - t0, 3)
            comb = res.stdout + "\n" + res.stderr
            m_st2 = re.search(r"STAGE2\s+.*?([\d.]+)s", comb) or re.search(r"stage2.*?([\d.]+)\s*s", comb, re.I)
            best_ep = max([float(x) for x in re.findall(r"Eprime\s+([0-9.eE+-]+)", comb)] or [0.0])
            best_me = max([float(x) for x in re.findall(r"MurphyE\([^)]*\)\s*=\s*([0-9.eE+-]+)", comb)] or [0.0])
            verify_lines = [l.strip() for l in comb.splitlines() if "VERIFY" in l or "mismatch" in l.lower()][:10]
            out["runs"].append({
                "label": label,
                "effort": eff,
                "rc": res.returncode,
                "wall_s": wall,
                "stage2_s": float(m_st2.group(1)) if m_st2 else None,
                "best_Eprime": best_ep,
                "best_MurphyE": best_me,
                "verify_lines": verify_lines,
            })
            print(f"[gpu-ropt] {label}: rc={res.returncode} wall={wall}s best_E'={best_ep:.3e}", flush=True)
    return out


def ensure_fb1(build: Path, poly_path: Path, lim1: int, out_fb: Path, nthreads: int) -> float:
    if out_fb.exists() and out_fb.stat().st_size > 1000:
        return 0.0
    t0 = time.perf_counter()
    cmd = [
        str(build / "sieve" / "makefb"),
        "-poly", str(poly_path),
        "-lim", str(lim1),
        "-side", "1",
        "-t", str(min(nthreads, 32)),
        "-out", str(out_fb),
    ]
    res = run_cmd(cmd, timeout=600)
    dt = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"makefb failed for {poly_path.name}: {res.stderr[-500:]}")
    print(f"[makefb] {poly_path.name} lim1={lim1} -> {out_fb.stat().st_size/1e6:.1f} MB in {dt}s", flush=True)
    return dt


def run_glas_single(
    exe: Path,
    poly_path: Path,
    fb1_path: Path,
    out_rels: Path,
    q0: int,
    q1: int,
    params: Dict[str, Any],
    nthreads: int,
    env_extra: Optional[Dict[str, str]] = None,
    timeout: int = 600,
) -> Dict[str, Any]:
    cmd = [
        str(exe),
        "-gpu",
        "-stats-stderr",
        "-poly", str(poly_path),
        "-fb1", str(fb1_path),
        "-q0", str(q0),
        "-q1", str(q1),
        "-A", str(params["A"]),
        "-sqside", str(params.get("sqside", 1)),
        "-t", str(nthreads),
        "-lim0", str(params["lim0"]),
        "-lim1", str(params["lim1"]),
        "-lpb0", str(params["lpb0"]),
        "-lpb1", str(params["lpb1"]),
        "-mfb0", str(params["mfb0"]),
        "-mfb1", str(params["mfb1"]),
        "-ncurves0", str(params["ncurves0"]),
        "-ncurves1", str(params["ncurves1"]),
        "-out", str(out_rels),
    ]
    if params.get("lambda0") is not None:
        cmd += ["-lambda0", str(params["lambda0"])]
    if params.get("lambda1") is not None:
        cmd += ["-lambda1", str(params["lambda1"])]
    if params.get("fill_bands") is not None:
        cmd += ["-fill-bands", str(params["fill_bands"])]

    merged_env = {"GLAS_GPU_STATS": "1"}
    if env_extra:
        merged_env.update(env_extra)
    res = run_cmd(cmd, env_extra=merged_env, timeout=timeout)
    if res.returncode != 0:
        return {"rc": res.returncode, "error": res.stderr[-800:], "ab_unique": 0, "steady_s": None}
    parsed = parse_glas_run(out_rels, res.stderr)
    parsed["rc"] = 0
    return parsed


def run_opt3_parity(workdir: Path, repo: Path, fb1_c210: Path, nthreads: int) -> Dict[str, Any]:
    poly = workdir / "polys" / "c210_best_3x.poly"
    q0, q1 = prime_range_for_count(275000000, 10)
    p = {
        "A": 31, "lim0": 260000000, "lim1": 600000000,
        "lpb0": 33, "lpb1": 34, "mfb0": 66, "mfb1": 102,
        "ncurves0": 0, "ncurves1": 0,
    }
    env = {"GLAS_COFAC_ADAPT": "0", "GLAS_FLT_HOST_MR": "0"}
    r_stock = run_glas_single(
        repo / "gpu-siever" / "glas-gpu", poly, fb1_c210,
        workdir / "results" / "parity_stock.rels", q0, q1, p, nthreads, env,
    )
    r_opt = run_glas_single(
        repo / "gpu-siever" / "glas-gpu-opt", poly, fb1_c210,
        workdir / "results" / "parity_opt.rels", q0, q1, p, nthreads, env,
    )
    s1 = r_stock.pop("_rel_pairs", set())
    s2 = r_opt.pop("_rel_pairs", set())
    sym_diff = len(s1 ^ s2)
    out = {
        "q0": q0, "q1": q1,
        "stock_rels": len(s1), "opt_rels": len(s2),
        "sym_diff": sym_diff,
        "stock_overflows": r_stock.get("overflows"),
        "opt_overflows": r_opt.get("overflows"),
        "slots_stock": r_stock.get("slots_line"),
        "slots_opt": r_opt.get("slots_line"),
    }
    print(f"[parity] stock={len(s1)} opt={len(s2)} sym_diff={sym_diff} ov={out['opt_overflows']}", flush=True)
    return out


def run_chunk_slope_h100(workdir: Path, repo: Path, fb1_c210: Path, nthreads: int) -> Dict[str, Any]:
    poly = workdir / "polys" / "c210_best_3x.poly"
    q0, q1 = prime_range_for_count(275000000, 17)
    p = {
        "A": 31, "lim0": 260000000, "lim1": 600000000,
        "lpb0": 33, "lpb1": 34, "mfb0": 66, "mfb1": 102,
        "ncurves0": 26, "ncurves1": 21,
    }
    points = []
    for k in (24, 26, 28, 30, 31):
        env = {
            "GLAS_GPU_SLOTS": "1",
            "GLAS_GPU_CHUNK": str(k),
            "GLAS_FLT_HOST_MR": "1",
            "GLAS_FILL_ROW_WINDOW": "0",
        }
        r = run_glas_single(
            repo / "gpu-siever" / "glas-gpu-opt", poly, fb1_c210,
            workdir / "results" / f"chunk_2p{k}.rels", q0, q1, p, nthreads, env,
        )
        r.pop("_rel_pairs", None)
        sweeps = (1 << 31) // (1 << k)
        pt = {
            "chunk": f"2^{k}",
            "chunk_log2": k,
            "sweeps_per_sq": sweeps,
            "fill_s": r.get("fill_s"),
            "region_s": r.get("region_s"),
            "steady_s": r.get("steady_s"),
            "ab_per_s": r.get("ab_per_s_steady"),
            "overflows": r.get("overflows"),
            "slots_line": r.get("slots_line"),
        }
        points.append(pt)
        print(f"[chunk 2^{k}] sweeps={sweeps} fill_s={pt['fill_s']} region_s={pt['region_s']} steady={pt['steady_s']} ab/s={pt['ab_per_s']}", flush=True)

    # OLS fit fill_s = a + b * sweeps
    valid = [pt for pt in points if pt["fill_s"] is not None]
    fit = {}
    if len(valid) >= 3:
        xs = [pt["sweeps_per_sq"] for pt in valid]
        ys = [pt["fill_s"] for pt in valid]
        mx = statistics.mean(xs)
        my = statistics.mean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom > 0:
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
            a = my - b * mx
            ss_tot = sum((y - my) ** 2 for y in ys)
            ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
            fit = {"a_area_work_s": round(a, 4), "b_per_sweep_s": round(b, 5), "r_squared": round(r2, 6)}
    return {"points": points, "ols_fit": fit}


def run_interleaved_4way(
    name: str,
    workdir: Path,
    repo: Path,
    poly: Path,
    fb1: Path,
    blocks: List[Tuple[str, int, int]],
    params: Dict[str, Any],
    target_rels: float,
    nthreads: int,
    reps: int = 2,
) -> Dict[str, Any]:
    configs = {
        "stock_hmr0": (repo / "gpu-siever" / "glas-gpu", {"GLAS_FLT_HOST_MR": "0"}),
        "stock_hmr1": (repo / "gpu-siever" / "glas-gpu", {"GLAS_FLT_HOST_MR": "1"}),
        "opt_hmr0": (repo / "gpu-siever" / "glas-gpu-opt", {"GLAS_FLT_HOST_MR": "0"}),
        "opt_hmr1": (repo / "gpu-siever" / "glas-gpu-opt", {"GLAS_FLT_HOST_MR": "1"}),
    }
    order_rep1 = ["stock_hmr0", "stock_hmr1", "opt_hmr0", "opt_hmr1"]
    order_rep2 = list(reversed(order_rep1))
    schedule = [(1, c) for c in order_rep1] + ([(2, c) for c in order_rep2] if reps >= 2 else [])

    raw_reps: Dict[str, List[Dict[str, Any]]] = {k: [] for k in configs}
    for rep_idx, cfg_name in schedule:
        exe, env_extra = configs[cfg_name]
        merged_env = dict(params.get("env", {}))
        merged_env.update(env_extra)
        tot_ab = 0
        tot_nq = 0
        tot_ov = 0
        sum_fields = {k: 0.0 for k in ("steady_s", "gpu_span_s", "fill_s", "region_s", "resieve_s", "filter_s", "thr_process_s")}
        blk_list = []
        slots_line = ""
        failed = None
        for bname, q0, q1 in blocks:
            out_p = workdir / "results" / f"{name}_{cfg_name}_r{rep_idx}_{bname}.rels"
            r = run_glas_single(exe, poly, fb1, out_p, q0, q1, params, nthreads, merged_env)
            r.pop("_rel_pairs", None)
            r["block"] = bname
            blk_list.append(r)
            if r.get("rc", 1) != 0:
                failed = r.get("error", "nonzero rc")
                break
            tot_ab += r.get("ab_unique", 0) or 0
            tot_nq += r.get("nq", 0) or 0
            tot_ov += r.get("overflows", 0) or 0
            slots_line = r.get("slots_line") or slots_line
            for f in sum_fields:
                sum_fields[f] += r.get(f) or 0.0
        if failed:
            raw_reps[cfg_name].append({"rep": rep_idx, "error": failed})
            print(f"[{name}] {cfg_name} r{rep_idx}: ERROR {failed[:120]}", flush=True)
            continue
        steady_s = sum_fields["steady_s"]
        abs_s = (tot_ab / steady_s) if steady_s > 0 else 0.0
        gpu_days = (target_rels / abs_s / 86400.0) if (abs_s > 0 and target_rels > 0) else None
        entry = {
            "rep": rep_idx,
            "total_nq": tot_nq,
            "ab_unique": tot_ab,
            "overflows": tot_ov,
            "ab_per_s_steady": round(abs_s, 4),
            "proj_gpu_days": round(gpu_days, 2) if gpu_days else None,
            "slots_line": slots_line,
            **{k: round(v, 3) for k, v in sum_fields.items()},
        }
        raw_reps[cfg_name].append(entry)
        print(f"[{name}] {cfg_name} r{rep_idx}: nq={tot_nq} ab={tot_ab} steady={steady_s:.2f}s ab/s={abs_s:.3f} days={entry['proj_gpu_days']} ov={tot_ov}", flush=True)

    summary = {}
    base_abs = None
    for cfg_name in order_rep1:
        ok = [x for x in raw_reps[cfg_name] if "error" not in x]
        if not ok:
            summary[cfg_name] = {"error": raw_reps[cfg_name]}
            continue
        mean_rec: Dict[str, Any] = {
            "ab_unique": round(statistics.mean(x["ab_unique"] for x in ok), 1),
            "overflows": sum(x["overflows"] for x in ok),
            "slots_line": ok[0].get("slots_line", ""),
        }
        for f in ("steady_s", "ab_per_s_steady", "gpu_span_s", "fill_s", "region_s", "resieve_s", "filter_s", "thr_process_s"):
            mean_rec[f] = round(statistics.mean(x[f] for x in ok), 4 if f == "ab_per_s_steady" else 3)
        if target_rels > 0 and mean_rec["ab_per_s_steady"] > 0:
            mean_rec["proj_gpu_days"] = round(target_rels / mean_rec["ab_per_s_steady"] / 86400.0, 2)
        if cfg_name == "stock_hmr0":
            base_abs = mean_rec["ab_per_s_steady"]
        if base_abs and base_abs > 0:
            mean_rec["gain_vs_stock_hmr0_pct"] = round((mean_rec["ab_per_s_steady"] / base_abs - 1.0) * 100.0, 2)
        summary[cfg_name] = mean_rec

    return {"target_rels": target_rels, "summary": summary, "reps": raw_reps}


def try_ncu_profile(workdir: Path, repo: Path, fb1_c210: Path, nthreads: int) -> Dict[str, Any]:
    ncu = shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if os.path.exists("/usr/local/cuda/bin/ncu") else None)
    if not ncu:
        return {"status": "skipped_no_ncu"}
    q0, q1 = prime_range_for_count(275000000, 2)
    poly = workdir / "polys" / "c210_best_3x.poly"
    out_p = workdir / "results" / "ncu_probe.rels"
    cmd = [
        ncu,
        "--target-processes", "all",
        "--kernel-name-base", "demangled",
        "--kernel-name", "regex:fill_kernel|region_kernel|resieve_small_kernel|filter_kernel|filter_prime_64_kernel",
        "--launch-count", "4",
        "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active",
        "--csv",
        str(repo / "gpu-siever" / "glas-gpu-opt"),
        "-gpu", "-poly", str(poly), "-fb1", str(fb1_c210),
        "-q0", str(q0), "-q1", str(q1),
        "-A", "31", "-sqside", "1", "-t", str(nthreads),
        "-lim0", "260000000", "-lim1", "600000000",
        "-lpb0", "33", "-lpb1", "34", "-mfb0", "66", "-mfb1", "102",
        "-ncurves0", "26", "-ncurves1", "21",
        "-out", str(out_p),
    ]
    res = run_cmd(cmd, timeout=240)
    if res.returncode != 0 or "ERR_NVGPUCTRPERM" in res.stderr:
        return {
            "status": "skipped_no_perf_perm",
            "stderr_tail": (res.stderr or res.stdout)[-400:],
        }
    (workdir / "results" / "ncu_h100.csv").write_text(res.stdout, encoding="utf-8")
    return {"status": "ok", "csv_lines": len(res.stdout.splitlines()), "preview": res.stdout.splitlines()[:25]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=os.path.expanduser("~/gnfs_phase4"))
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 16, 32))
    ap.add_argument("--skip-ropt", action="store_true")
    ap.add_argument("--skip-rsa250", action="store_true")
    ap.add_argument("--skip-ncu", action="store_true")
    args = ap.parse_args()

    workdir = Path(args.workdir).resolve()
    repo = workdir / "cado-nfs-gpu"
    build = repo / "gpu-siever" / "build" / "cado-sieve"
    report_path = workdir / "results" / "phase4_h100_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {
        "meta": {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "workdir": str(workdir),
            "threads": args.threads,
        }
    }

    def save():
        report["meta"]["updated_at"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 0. Hardware probe
    report["hardware"] = probe_hardware()
    save()
    print("[0/6] Hardware probed:", report["hardware"].get("nvidia_smi", "?"), flush=True)

    # 1. gpu-ropt parity + e1/e3 bench
    if not args.skip_ropt:
        report["gpu_ropt_h100"] = run_gpu_ropt_bench(workdir, repo, build, min(args.threads, 16))
        save()

    # Build factor bases
    fb1_c210 = workdir / "results" / "fb1_c210_best3x.txt"
    fb1_c230 = workdir / "results" / "fb1_c230_best.txt"
    ensure_fb1(build, workdir / "polys" / "c210_best_3x.poly", 600000000, fb1_c210, args.threads)
    ensure_fb1(build, workdir / "polys" / "c230_best.poly", 1644872548, fb1_c230, args.threads)

    # 2. Deterministic parity (GLAS_COFAC_ADAPT=0, -ncurves 0)
    report["glas_opt3_parity"] = run_opt3_parity(workdir, repo, fb1_c210, min(args.threads, 16))
    save()

    # 3. Slot-pinned chunk slope up to 2^31
    report["chunk_slope_h100_slots1"] = run_chunk_slope_h100(workdir, repo, fb1_c210, min(args.threads, 16))
    save()

    # 4A. c210_best_3x lpb(33,34) 4-way x 2-rep (49q)
    c210_blocks = [
        ("low", *prime_range_for_count(275000000, 17)),
        ("mid", *prime_range_for_count(277000000, 16)),
        ("high", *prime_range_for_count(279000000, 16)),
    ]
    c210_params = {
        "A": 31, "lim0": 260000000, "lim1": 600000000,
        "lpb0": 33, "lpb1": 34, "mfb0": 66, "mfb1": 102,
        "ncurves0": 26, "ncurves1": 21,
        "env": {"GLAS_FILL_ROW_WINDOW": "16"},
    }
    report["c210_lpb33_34_h100"] = run_interleaved_4way(
        "c210_best3x", workdir, repo, workdir / "polys" / "c210_best_3x.poly", fb1_c210,
        c210_blocks, c210_params, 1159740538.0, min(args.threads, 16), reps=2,
    )
    save()

    # 4B. c230_best (RSA-768) 4-way x 2-rep (exact 45q from Phase 3)
    c230_blocks = [
        ("low", 822436274, 822436632),
        ("mid", 827919182, 827919552),
        ("high", 833402090, 833402304),
    ]
    c230_params = {
        "A": 31, "lim0": 980000000, "lim1": 1644872548,
        "lpb0": 34, "lpb1": 35, "mfb0": 77, "mfb1": 108,
        "lambda0": 2.26, "lambda1": 3.09,
        "ncurves0": 33, "ncurves1": 31,
        "env": {},
    }
    report["c230_best_h100_45q"] = run_interleaved_4way(
        "c230_best", workdir, repo, workdir / "polys" / "c230_best.poly", fb1_c230,
        c230_blocks, c230_params, 2252547480.0, args.threads, reps=2,
    )
    save()

    # 5A. Official rsa240 (15q = 5+5+5, stock vs opt)
    fb1_r240 = workdir / "results" / "fb1_rsa240.txt"
    ensure_fb1(build, workdir / "polys" / "rsa240.poly", 2100000000, fb1_r240, args.threads)
    r240_blocks = [
        ("low", *prime_range_for_count(800000000, 5)),
        ("mid", *prime_range_for_count(820000000, 5)),
        ("high", *prime_range_for_count(840000000, 5)),
    ]
    r240_params = {
        "A": 32, "lim0": 1800000000, "lim1": 2100000000,
        "lpb0": 36, "lpb1": 37, "mfb0": 72, "mfb1": 111,
        "lambda0": 2.0, "lambda1": 3.0,
        "ncurves0": 100, "ncurves1": 35, "fill_bands": 2,
        "env": {},
    }
    report["rsa240_h100_15q"] = run_interleaved_4way(
        "rsa240", workdir, repo, workdir / "polys" / "rsa240.poly", fb1_r240,
        r240_blocks, r240_params, 0.0, args.threads, reps=1,
    )
    save()

    # 5B. Official rsa250 (15q = 5+5+5, stock vs opt)
    if not args.skip_rsa250:
        fb1_r250 = workdir / "results" / "fb1_rsa250.txt"
        ensure_fb1(build, workdir / "polys" / "rsa250.poly", 2147483648, fb1_r250, args.threads)
        r250_blocks = [
            ("low", *prime_range_for_count(900000000, 5)),
            ("mid", *prime_range_for_count(925000000, 5)),
            ("high", *prime_range_for_count(950000000, 5)),
        ]
        r250_params = {
            "A": 33, "lim0": 2147483648, "lim1": 2147483648,
            "lpb0": 36, "lpb1": 37, "mfb0": 72, "mfb1": 111,
            "ncurves0": 50, "ncurves1": 35, "fill_bands": 2,
            "env": {},
        }
        report["rsa250_h100_15q"] = run_interleaved_4way(
            "rsa250", workdir, repo, workdir / "polys" / "rsa250.poly", fb1_r250,
            r250_blocks, r250_params, 0.0, args.threads, reps=1,
        )
        save()

    # 6. Optional ncu hardware profiling
    if not args.skip_ncu:
        report["ncu_profile"] = try_ncu_profile(workdir, repo, fb1_c210, min(args.threads, 16))
        save()

    report["meta"]["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    print(f"=== PHASE 4 SUITE COMPLETE -> {report_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
