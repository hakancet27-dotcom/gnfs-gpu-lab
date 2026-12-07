#!/usr/bin/env python3
"""Recover existing H100 .rels results, run GLAS_GPU_STATS=1 breakdown,
gpu-ropt H100 benchmark (correct flags), and optional sudo ncu profile."""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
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


def prime_range_for_count(q0_start: int, count: int) -> Tuple[int, int]:
    primes: List[int] = []
    cur = q0_start if q0_start % 2 == 1 else q0_start + 1
    while len(primes) < count:
        if is_prime(cur):
            primes.append(cur)
        cur += 2
    return q0_start, primes[-1] + 1


def parse_glas_output(out_path: Path, stderr_text: str = "") -> Dict[str, Any]:
    text = out_path.read_text(encoding="utf-8", errors="replace") if out_path.exists() else ""
    combined = text + "\n" + stderr_text

    # Actual format in CADO glas.cpp:
    # Total 476 reports [0.009832s/r, 26.44r/sq] in 4.68 elapsed s [483.0% CPU]
    # Thread seconds: 2.18 sieve, 19.27 process
    # Phases: 1.84 s startup, 2.84 s steady, 0.00 s tail, 18 special-q
    # Cofactor candidates: 33192 host, 12014 device
    m_tot = re.search(r"#\s*Total\s+(\d+)\s+reports.*?in\s+([\d.]+)\s+elapsed", combined)
    m_ph = re.search(
        r"#\s*Phases:\s*([\d.]+)\s*s startup,\s*([\d.]+)\s*s steady,\s*([\d.]+)\s*s tail,\s*(\d+)\s*special-q",
        combined,
    )
    m_thr = re.search(r"#\s*Thread seconds:\s*([\d.]+)\s*sieve,\s*([\d.]+)\s*process", combined)
    m_cof = re.search(r"#\s*Cofactor candidates:\s*(\d+)\s*host,\s*(\d+)\s*device", combined)
    m_ov = re.search(r"(\d+)\s+bucket overflows?", combined)
    # GPU stats printed by sieve_core_gpu*.cu when GLAS_GPU_STATS=1
    m_gpu = re.search(
        r"#\s*GPU(?:\s+stages)?:\s*transform\s+([\d.]+)s,\s*fill\s+([\d.]+)s,\s*region\s+([\d.]+)s,\s*tiny\s+([\d.]+)s,\s*resieve_s\s+([\d.]+)s,\s*filter\s+([\d.]+)s,\s*ecm\s+([\d.]+)s",
        combined,
    )
    m_span = re.search(r"#\s*GPU span:\s*([\d.]+)s", combined)
    slots_line = next((l.strip() for l in combined.splitlines() if l.startswith("# GPU slots:")), "")

    # Unique (a,b) pairs directly from relation lines
    ab_set = set()
    rel_count = 0
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        rel_count += 1
        ab_set.add(ln.split(":", 1)[0].strip())

    steady_s = float(m_ph.group(2)) if m_ph else None
    ab_unique = len(ab_set) if ab_set else (int(m_tot.group(1)) if m_tot else 0)
    return {
        "exists": out_path.exists(),
        "nq": int(m_ph.group(4)) if m_ph else None,
        "reports": int(m_tot.group(1)) if m_tot else rel_count,
        "ab_unique": ab_unique,
        "overflows": int(m_ov.group(1)) if m_ov else 0,
        "wall_s": float(m_tot.group(2)) if m_tot else None,
        "startup_s": float(m_ph.group(1)) if m_ph else None,
        "steady_s": steady_s,
        "tail_s": float(m_ph.group(3)) if m_ph else None,
        "ab_per_s_steady": round(ab_unique / steady_s, 4) if (steady_s and steady_s > 0) else None,
        "thr_sieve_s": float(m_thr.group(1)) if m_thr else None,
        "thr_process_s": float(m_thr.group(2)) if m_thr else None,
        "cof_host": int(m_cof.group(1)) if m_cof else None,
        "cof_device": int(m_cof.group(2)) if m_cof else None,
        "gpu_span_s": float(m_span.group(1)) if m_span else None,
        "transform_s": float(m_gpu.group(1)) if m_gpu else None,
        "fill_s": float(m_gpu.group(2)) if m_gpu else None,
        "region_s": float(m_gpu.group(3)) if m_gpu else None,
        "tiny_s": float(m_gpu.group(4)) if m_gpu else None,
        "resieve_s": float(m_gpu.group(5)) if m_gpu else None,
        "filter_s": float(m_gpu.group(6)) if m_gpu else None,
        "ecm_s": float(m_gpu.group(7)) if m_gpu else None,
        "slots_line": slots_line,
    }


def aggregate_4way_from_disk(res_dir: Path, prefix: str, target_rels: float, reps: int = 2) -> Dict[str, Any]:
    cfgs = ["stock_hmr0", "stock_hmr1", "opt_hmr0", "opt_hmr1"]
    blocks = ("low", "mid", "high")
    out_reps: Dict[str, List[Dict[str, Any]]] = {}
    summary: Dict[str, Any] = {}
    base_abs = None

    for cfg in cfgs:
        rep_list = []
        for rep_idx in range(1, reps + 1):
            blk_recs = []
            ok = True
            for b in blocks:
                p = res_dir / f"{prefix}_{cfg}_r{rep_idx}_{b}.rels"
                if not p.exists():
                    ok = False
                    break
                blk_recs.append(parse_glas_output(p))
            if not ok or not blk_recs:
                continue
            tot_nq = sum(x["nq"] or 0 for x in blk_recs)
            tot_ab = sum(x["ab_unique"] or 0 for x in blk_recs)
            tot_ov = sum(x["overflows"] or 0 for x in blk_recs)
            tot_steady = sum(x["steady_s"] or 0.0 for x in blk_recs)
            tot_wall = sum(x["wall_s"] or 0.0 for x in blk_recs)
            tot_proc = sum(x["thr_process_s"] or 0.0 for x in blk_recs)
            abs_s = (tot_ab / tot_steady) if tot_steady > 0 else 0.0
            days = (target_rels / abs_s / 86400.0) if (abs_s > 0 and target_rels > 0) else None
            rep_list.append({
                "rep": rep_idx,
                "nq": tot_nq,
                "ab_unique": tot_ab,
                "overflows": tot_ov,
                "steady_s": round(tot_steady, 3),
                "wall_s": round(tot_wall, 3),
                "thr_process_s": round(tot_proc, 3),
                "ab_per_s_steady": round(abs_s, 4),
                "proj_gpu_days": round(days, 2) if days else None,
            })
        out_reps[cfg] = rep_list
        if rep_list:
            m_abs = round(statistics.mean(x["ab_per_s_steady"] for x in rep_list), 4)
            if cfg == "stock_hmr0":
                base_abs = m_abs
            mean_days = round(target_rels / m_abs / 86400.0, 2) if (m_abs > 0 and target_rels > 0) else None
            summary[cfg] = {
                "reps_ok": len(rep_list),
                "nq": rep_list[0]["nq"],
                "ab_unique": round(statistics.mean(x["ab_unique"] for x in rep_list), 1),
                "overflows": sum(x["overflows"] for x in rep_list),
                "steady_s": round(statistics.mean(x["steady_s"] for x in rep_list), 3),
                "wall_s": round(statistics.mean(x["wall_s"] for x in rep_list), 3),
                "thr_process_s": round(statistics.mean(x["thr_process_s"] for x in rep_list), 3),
                "ab_per_s_steady": m_abs,
                "proj_gpu_days": mean_days,
                "gain_vs_stock_hmr0_pct": round((m_abs / base_abs - 1.0) * 100.0, 2) if (base_abs and base_abs > 0) else None,
            }
    return {"target_rels": target_rels, "summary": summary, "reps": out_reps}


def run_cmd(cmd: List[str], env_extra: Optional[Dict[str, str]] = None, timeout: int = 600) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)


def run_ropt_h100(workdir: Path, repo: Path, build: Path) -> Dict[str, Any]:
    cpu_ropt = build / "polyselect" / "polyselect_ropt"
    gpu_ropt = repo / "gpu-siever" / "gpu-ropt"
    polys = workdir / "polys" / "true_best_0_8.polys"
    out: Dict[str, Any] = {"threads": 16, "runs": []}
    for eff in (1, 3):
        for label, exe, env_extra in [
            (f"cpu_e{eff}", cpu_ropt, {}),
            (f"gpu_e{eff}", gpu_ropt, {"GPU_ROPT_VERIFY": "1"} if eff == 1 else {}),
        ]:
            t0 = time.perf_counter()
            res = run_cmd(
                [
                    str(exe),
                    "-inputpolys", str(polys),
                    "-t", "16",
                    "-ropteffort", str(eff),
                    "-area", "5.9e17",
                    "-Bf", "34360000000",
                    "-Bg", "17180000000",
                ],
                env_extra=env_extra,
                timeout=360,
            )
            wall = round(time.perf_counter() - t0, 3)
            comb = res.stdout + "\n" + res.stderr
            # Parse root-sieve timing summaries in polyselect_ropt
            s2_times = [float(x) for x in re.findall(r"Stage 2 took\s+([\d.]+)s", comb, re.I)]
            tot_s2 = round(sum(s2_times), 3) if s2_times else None
            best_ep = max([float(x) for x in re.findall(r"Eprime\s+([0-9.eE+-]+)", comb)] or [0.0])
            best_me = max([float(x) for x in re.findall(r"MurphyE\([^)]*\)\s*=\s*([0-9.eE+-]+)", comb)] or [0.0])
            ver = [l.strip() for l in comb.splitlines() if "VERIFY" in l or "mismatch" in l.lower()][:10]
            rec = {
                "label": label, "effort": eff, "rc": res.returncode,
                "wall_s": wall, "stage2_sum_s": tot_s2,
                "best_Eprime": best_ep, "best_MurphyE": best_me,
                "verify_lines": ver,
                "tail": comb.splitlines()[-15:] if res.returncode != 0 else [],
            }
            out["runs"].append(rec)
            print(f"[ropt-h100] {label}: rc={res.returncode} wall={wall}s E'={best_ep:.3e} MurphyE={best_me:.3e}", flush=True)
    return out


def run_gpu_stats_probe(workdir: Path, repo: Path) -> Dict[str, Any]:
    res_dir = workdir / "results"
    fb_c210 = res_dir / "fb1_c210_best3x.txt"
    fb_c230 = res_dir / "fb1_c230_best.txt"
    fb_r240 = res_dir / "fb1_rsa240.txt"
    poly_c210 = workdir / "polys" / "c210_best_3x.poly"
    poly_c230 = workdir / "polys" / "c230_best.poly"
    poly_r240 = workdir / "polys" / "rsa240.poly"

    stats: Dict[str, Any] = {"chunk_slope_slots1": [], "c230_low_15q": {}, "rsa240_low_5q": {}}

    # 1. Chunk slope with GLAS_GPU_STATS=1 + GLAS_GPU_SLOTS=1
    q0_c210, q1_c210 = prime_range_for_count(275000000, 17)
    for k in (24, 26, 28, 30, 31):
        out_p = res_dir / f"stats_chunk_2p{k}.rels"
        cmd = [
            str(repo / "gpu-siever" / "glas-gpu-opt"), "-gpu", "-stats-stderr",
            "-poly", str(poly_c210), "-fb1", str(fb_c210),
            "-q0", str(q0_c210), "-q1", str(q1_c210),
            "-A", "31", "-sqside", "1", "-t", "16",
            "-lim0", "260000000", "-lim1", "600000000",
            "-lpb0", "33", "-lpb1", "34", "-mfb0", "66", "-mfb1", "102",
            "-ncurves0", "26", "-ncurves1", "21",
            "-out", str(out_p),
        ]
        env = {
            "GLAS_GPU_STATS": "1",
            "GLAS_GPU_SLOTS": "1",
            "GLAS_GPU_CHUNK": str(k),
            "GLAS_FLT_HOST_MR": "1",
            "GLAS_FILL_ROW_WINDOW": "0",
        }
        r = run_cmd(cmd, env_extra=env, timeout=180)
        p = parse_glas_output(out_p, r.stderr)
        p["chunk"] = f"2^{k}"
        p["sweeps_per_sq"] = (1 << 31) // (1 << k)
        stats["chunk_slope_slots1"].append(p)
        print(f"[stats-chunk 2^{k}] steady={p['steady_s']} fill={p['fill_s']} region={p['region_s']} ab/s={p['ab_per_s_steady']} | {p['slots_line'][:70]}", flush=True)

    # OLS on chunk_slope_slots1
    valid = [pt for pt in stats["chunk_slope_slots1"] if pt.get("fill_s") is not None]
    if len(valid) >= 3:
        xs = [pt["sweeps_per_sq"] for pt in valid]
        ys = [pt["fill_s"] for pt in valid]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom > 0:
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
            a = my - b * mx
            ss_tot = sum((y - my) ** 2 for y in ys)
            ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
            stats["chunk_ols"] = {"a_area_s": round(a, 4), "b_sweep_s": round(b, 5), "r2": round(1 - ss_res / ss_tot, 6) if ss_tot > 0 else 1.0}

    # 2. c230_best low 15q stage breakdown (native H100 auto-slots + chunk 2^31)
    for cname, exe, hmr in [
        ("stock_hmr0", "glas-gpu", "0"),
        ("stock_hmr1", "glas-gpu", "1"),
        ("opt_hmr0", "glas-gpu-opt", "0"),
        ("opt_hmr1", "glas-gpu-opt", "1"),
    ]:
        out_p = res_dir / f"stats_c230_{cname}.rels"
        cmd = [
            str(repo / "gpu-siever" / exe), "-gpu", "-stats-stderr",
            "-poly", str(poly_c230), "-fb1", str(fb_c230),
            "-q0", "822436274", "-q1", "822436632",
            "-A", "31", "-sqside", "1", "-t", "26",
            "-lim0", "980000000", "-lim1", "1644872548",
            "-lpb0", "34", "-lpb1", "35", "-mfb0", "77", "-mfb1", "108",
            "-lambda0", "2.26", "-lambda1", "3.09",
            "-ncurves0", "33", "-ncurves1", "31",
            "-out", str(out_p),
        ]
        r = run_cmd(cmd, env_extra={"GLAS_GPU_STATS": "1", "GLAS_FLT_HOST_MR": hmr}, timeout=180)
        p = parse_glas_output(out_p, r.stderr)
        stats["c230_low_15q"][cname] = p
        print(f"[stats-c230 {cname}] steady={p['steady_s']} ab/s={p['ab_per_s_steady']} fill={p['fill_s']} reg={p['region_s']} rs={p['resieve_s']} flt={p['filter_s']} | {p['slots_line'][:70]}", flush=True)

    # 3. rsa240 low 5q stage breakdown (native H100 slots/chunk)
    q0_r240, q1_r240 = prime_range_for_count(800000000, 5)
    for cname, exe, hmr in [
        ("stock_hmr1", "glas-gpu", "1"),
        ("opt_hmr0", "glas-gpu-opt", "0"),
        ("opt_hmr1", "glas-gpu-opt", "1"),
    ]:
        out_p = res_dir / f"stats_r240_{cname}.rels"
        cmd = [
            str(repo / "gpu-siever" / exe), "-gpu", "-stats-stderr",
            "-poly", str(poly_r240), "-fb1", str(fb_r240),
            "-q0", str(q0_r240), "-q1", str(q1_r240),
            "-A", "32", "-sqside", "1", "-t", "26",
            "-lim0", "1800000000", "-lim1", "2100000000",
            "-lpb0", "36", "-lpb1", "37", "-mfb0", "72", "-mfb1", "111",
            "-lambda0", "2.0", "-lambda1", "3.0",
            "-ncurves0", "100", "-ncurves1", "35", "-fill-bands", "2",
            "-out", str(out_p),
        ]
        r = run_cmd(cmd, env_extra={"GLAS_GPU_STATS": "1", "GLAS_FLT_HOST_MR": hmr}, timeout=240)
        p = parse_glas_output(out_p, r.stderr)
        stats["rsa240_low_5q"][cname] = p
        print(f"[stats-rsa240 {cname}] steady={p['steady_s']} ab/s={p['ab_per_s_steady']} fill={p['fill_s']} reg={p['region_s']} rs={p['resieve_s']} flt={p['filter_s']} | {p['slots_line'][:70]}", flush=True)

    return stats


def run_sudo_ncu(workdir: Path, repo: Path) -> Dict[str, Any]:
    ncu = shutil.which("ncu") or ("/usr/local/cuda/bin/ncu" if os.path.exists("/usr/local/cuda/bin/ncu") else None)
    if not ncu:
        return {"status": "no_ncu_binary"}
    q0, q1 = prime_range_for_count(275000000, 2)
    poly = workdir / "polys" / "c210_best_3x.poly"
    fb1 = workdir / "results" / "fb1_c210_best3x.txt"
    out_p = workdir / "results" / "ncu_probe.rels"
    prefix = ["sudo", "-n"] if os.geteuid() != 0 else []
    cmd = prefix + [
        ncu, "--target-processes", "all",
        "--kernel-name-base", "demangled",
        "--kernel-name", "regex:fill_kernel|region_kernel|resieve_small_kernel|filter_kernel|filter_prime_64_kernel",
        "--launch-count", "4",
        "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active",
        "--csv",
        str(repo / "gpu-siever" / "glas-gpu-opt"),
        "-gpu", "-poly", str(poly), "-fb1", str(fb1),
        "-q0", str(q0), "-q1", str(q1),
        "-A", "31", "-sqside", "1", "-t", "16",
        "-lim0", "260000000", "-lim1", "600000000",
        "-lpb0", "33", "-lpb1", "34", "-mfb0", "66", "-mfb1", "102",
        "-ncurves0", "26", "-ncurves1", "21",
        "-out", str(out_p),
    ]
    res = run_cmd(cmd, timeout=180)
    if res.returncode != 0 or "ERR_NVGPUCTRPERM" in res.stderr:
        return {"status": "no_perm_or_failed", "rc": res.returncode, "tail": (res.stderr or res.stdout)[-400:]}
    csv_path = workdir / "results" / "ncu_h100.csv"
    csv_path.write_text(res.stdout, encoding="utf-8")
    return {"status": "ok", "lines": len(res.stdout.splitlines()), "csv_path": str(csv_path)}


def main() -> int:
    workdir = Path(os.path.expanduser("~/gnfs_phase4")).resolve()
    repo = workdir / "cado-nfs-gpu"
    build = repo / "gpu-siever" / "build" / "cado-sieve"
    res_dir = workdir / "results"
    prev_path = res_dir / "phase4_h100_report.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}

    final: Dict[str, Any] = {
        "meta": {
            "recovered_at": datetime.now(timezone.utc).isoformat(),
            "workdir": str(workdir),
        },
        "hardware": prev.get("hardware", {}),
        "glas_opt3_parity": prev.get("glas_opt3_parity", {}),
        "recovered_from_disk": {
            "c210_best3x_lpb33_34_49q": aggregate_4way_from_disk(res_dir, "c210_best3x", 1159740538.0, reps=2),
            "c230_best_lpb34_35_45q": aggregate_4way_from_disk(res_dir, "c230_best", 2252547480.0, reps=2),
            "rsa240_15q": aggregate_4way_from_disk(res_dir, "rsa240", 0.0, reps=1),
            "rsa250_15q": aggregate_4way_from_disk(res_dir, "rsa250", 0.0, reps=1),
        },
    }
    out_path = res_dir / "phase4_h100_final.json"
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("[1/4] Recovered disk .rels ->", out_path, flush=True)

    final["glas_gpu_stats_h100"] = run_gpu_stats_probe(workdir, repo)
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")

    final["gpu_ropt_h100"] = run_ropt_h100(workdir, repo, build)
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")

    ncu_prev = prev.get("ncu_profile", {})
    if ncu_prev.get("status") == "ok":
        final["ncu_profile"] = ncu_prev
    else:
        final["ncu_profile"] = run_sudo_ncu(workdir, repo)
    final["meta"]["finished_at"] = datetime.now(timezone.utc).isoformat()
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("[DONE] Saved complete H100 final report ->", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
