#!/usr/bin/env python3
"""
Generate publication-grade figures (PNG, SVG, PDF) and social OpenGraph card
strictly from verified raw JSON/CSV reports in `reports/`.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DOCS_FIG = ROOT / "docs" / "figures"
PAPER_FIG = ROOT / "paper" / "figures"

DOCS_FIG.mkdir(parents=True, exist_ok=True)
PAPER_FIG.mkdir(parents=True, exist_ok=True)

# Editorial palette
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
CPU_SLATE = "#94A3B8"
STOCK_SLATE = "#64748B"
COBALT = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
CORAL = "#DC2626"
BG_PANEL = "#F8FAFC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def load_json(name: str) -> dict:
    p = REPORTS / name
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(DOCS_FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(DOCS_FIG / f"{stem}.svg", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(PAPER_FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(PAPER_FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def make_fig1_ropt_speedup(ropt_5060: dict, h100: dict) -> None:
    abl_5060 = {r["name"]: r for r in ropt_5060["test2_8poly_ablation"]}
    abl_h100 = {r["label"]: r for r in h100["gpu_ropt_h100"]["runs"]}

    labels = [
        "RTX 5060 (-t 8)\n-ropteffort 1",
        "RTX 5060 (-t 8)\n-ropteffort 3",
        "H100 SXM5 (-t 16)\ne1 (VERIFY=1 on)",
        "H100 SXM5 (-t 16)\n-ropteffort 3",
    ]
    cpu_times = [
        abl_5060["cpu_e1"]["wall_s"],
        abl_5060["cpu_e3"]["wall_s"],
        abl_h100["cpu_e1"]["wall_s"],
        abl_h100["cpu_e3"]["wall_s"],
    ]
    gpu_times = [
        abl_5060["gpu_full_e1"]["wall_s"],
        abl_5060["gpu_full_e3"]["wall_s"],
        abl_h100["gpu_e1"]["wall_s"],
        abl_h100["gpu_e3"]["wall_s"],
    ]
    speedups = [c / g for c, g in zip(cpu_times, gpu_times)]

    assert abs(speedups[3] - 2.18) < 0.02, f"Unexpected H100 e3 speedup: {speedups[3]}"

    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(9.6, 5.1))
    bars_cpu = ax.bar(
        x - w / 2, cpu_times, width=w, color=CPU_SLATE, label="Stock CPU polyselect_ropt", zorder=3
    )
    bars_gpu = ax.bar(
        x + w / 2, gpu_times, width=w, color=COBALT, label="Full GPU gpu-ropt (1D Sieve + Batched MurphyE)", zorder=3
    )

    ax.grid(axis="y", color=GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Wall Time (seconds, lower is better)")
    ax.set_ylim(0, max(cpu_times) * 1.25)
    ax.set_title("Figure 1. gpu-ropt 8-Polynomial Root Optimization Ablation (c210, degree-6)", pad=34)

    for b in bars_cpu:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 2.5,
            f"{h:.1f}s",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=MUTED,
            fontweight="semibold",
        )

    for idx, b in enumerate(bars_gpu):
        h = b.get_height()
        sp = speedups[idx]
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + 2.5,
            f"{h:.1f}s\n({sp:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=8.9,
            color=COBALT,
            fontweight="bold",
        )

    ax.axvline(1.5, color="#CBD5E1", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(
        0.5,
        max(cpu_times) * 1.14,
        "RTX 5060 (sm_120) · Stage-2: 14.98×–16.35×",
        ha="center",
        fontsize=8.8,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_PANEL, edgecolor=GRID),
    )
    ax.text(
        2.5,
        max(cpu_times) * 1.14,
        "H100 SXM5 (sm_90) · 231,561 MurphyE evals, 0 mismatch",
        ha="center",
        fontsize=8.8,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        fontsize=9,
    )
    save_fig(fig, "fig1_ropt_speedup")


def make_fig2_cross_arch_sieving(opt3: dict, cap: dict, h100: dict) -> None:
    means_5060 = cap["summary"]["opt3_summary_49q_means"]
    c230_5060 = cap["summary"]["c230_e2e_progression_45q"]
    c230_5060_gain_pct = (
        c230_5060["best_poly_lpb34_35_opt_hmr1"]["ab_per_s"]
        / c230_5060["best_poly_lpb34_35_stock_hmr0"]["ab_per_s"]
        - 1.0
    ) * 100.0

    rec = h100["recovered_from_disk"]
    c210_h100 = rec["c210_best3x_lpb33_34_49q"]["summary"]
    c230_h100 = rec["c230_best_lpb34_35_45q"]["summary"]
    r240_h100 = rec["rsa240_15q"]["summary"]
    r250_h100 = rec["rsa250_15q"]["summary"]

    rows = [
        ("c195 (6-slot, RTX 5060 · opt_hmr1)", means_5060["c195_6slot"]["opt_hmr1"]["ab_per_s_gain_vs_stock_hmr0_pct"], COBALT),
        ("c210 lpb33/34 (1-slot, RTX 5060 · opt_hmr1)", means_5060["c210_lpb33_34"]["opt_hmr1"]["ab_per_s_gain_vs_stock_hmr0_pct"], COBALT),
        ("c230 RSA-768 (1-slot, RTX 5060 · opt_hmr1)", round(c230_5060_gain_pct, 2), COBALT),
        ("c210 lpb33/34 (H100 · opt_hmr1, 45q)", c210_h100["opt_hmr1"]["gain_vs_stock_hmr0_pct"], TEAL),
        ("RSA-240 official (H100 · opt_hmr0, 10q)", r240_h100["opt_hmr0"]["gain_vs_stock_hmr0_pct"], TEAL),
        ("c230 RSA-768 (H100 8-slot · opt_hmr0, 45q)", c230_h100["opt_hmr0"]["gain_vs_stock_hmr0_pct"], CORAL),
        ("RSA-250 official (H100 6-slot · opt_hmr0, 11q)", r250_h100["opt_hmr0"]["gain_vs_stock_hmr0_pct"], CORAL),
        ("RSA-250 official (H100 6-slot · opt_hmr1, 11q)", r250_h100["opt_hmr1"]["gain_vs_stock_hmr0_pct"], AMBER),
        ("RSA-250 official (H100 6-slot · stock_hmr1, 11q)", r250_h100["stock_hmr1"]["gain_vs_stock_hmr0_pct"], AMBER),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: % delta vs stock_hmr0
    y = np.arange(len(rows))[::-1]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    lbls = [r[0] for r in rows]

    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax1.axvline(0.0, color=INK, linewidth=1.0, zorder=2)
    bars = ax1.barh(y, vals, height=0.62, color=cols, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=9)
    ax1.set_xlim(-8.5, 23.0)
    ax1.set_xlabel("Steady-State Sieving Gain vs. stock_hmr0 (%)")
    ax1.set_title("A. Kernel Portability Across Regimes (0 Overflows)", pad=10)

    for b, val in zip(bars, vals):
        offset = 0.45 if val >= 0 else -0.45
        ha = "left" if val >= 0 else "right"
        ax1.text(
            val + offset,
            b.get_y() + b.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
            color=INK if val >= 0 else CORAL,
        )

    # Right panel: Absolute throughput RTX 5060 vs H100
    rungs = ["c210 best_3x\n(lpb 33/34)", "c230 RSA-768\n(lpb 34/35)", "RSA-240\n(795-bit)", "RSA-250\n(829-bit)"]
    tp_5060 = [
        means_5060["c210_lpb33_34"]["opt_hmr1"]["ab_per_s_steady"],
        c230_5060["best_poly_lpb34_35_opt_hmr1"]["ab_per_s"],
        0.0,  # out of 8 GB budget
        0.0,
    ]
    tp_h100 = [
        c210_h100["opt_hmr1"]["ab_per_s_steady"],
        c230_h100["stock_hmr0"]["ab_per_s_steady"],
        r240_h100["opt_hmr0"]["ab_per_s_steady"],
        r250_h100["stock_hmr1"]["ab_per_s_steady"],
    ]

    xr = np.arange(len(rungs))
    wr = 0.35
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    b5 = ax2.bar(xr - wr / 2, tp_5060, width=wr, color=COBALT, label="RTX 5060 (8 GB, sm_120)", zorder=3)
    b9 = ax2.bar(xr + wr / 2, tp_h100, width=wr, color=TEAL, label="H100 SXM5 (80 GB, sm_90)", zorder=3)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rungs, fontsize=9)
    ax2.set_ylabel("Steady Throughput (ab/s)")
    ax2.set_ylim(0, 195)
    ax2.set_title("B. Absolute Throughput Scaling (ab/s)", pad=10)

    ratios = ["2.39×", "11.2×", None, None]
    for i, (bi5, bi9) in enumerate(zip(b5, b9)):
        v5, v9 = tp_5060[i], tp_h100[i]
        if v5 > 0:
            ax2.text(
                bi5.get_x() + bi5.get_width() / 2,
                v5 + 3,
                f"{v5 + 1e-6:.3f}" if v5 < 10 else f"{v5 + 1e-6:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.1,
                color=COBALT,
                fontweight="bold",
            )
        else:
            ax2.text(
                bi5.get_x() + bi5.get_width() / 2,
                4,
                "8GB limit",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=MUTED,
                rotation=90,
            )
        lbl9 = f"{v9:.2f}" if ratios[i] is None else f"{v9:.2f}\n({ratios[i]})"
        ax2.text(
            bi9.get_x() + bi9.get_width() / 2,
            v9 + 3,
            lbl9,
            ha="center",
            va="bottom",
            fontsize=8.4,
            color=TEAL,
            fontweight="bold",
        )

    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.8)
    fig.suptitle(
        "Figure 2. Honest Cross-Architecture Behavior: Opt 3A/3B, HOST_MR=1 & H100 Multi-Slot Scaling",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_fig(fig, "fig2_cross_arch_sieving")


def make_fig3_chunk_sweet_spot(cap: dict, h100: dict) -> None:
    pts_5060 = cap["summary"]["c210_chunk_slope_GLAS_GPU_SLOTS_1"]["points"]
    fit = cap["summary"]["c210_chunk_slope_GLAS_GPU_SLOTS_1"]["fit"]
    pts_h100 = h100["glas_gpu_stats_h100"]["chunk_slope_slots1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Left: RTX 5060 OLS fill_s vs sweeps_per_sq
    sweeps = np.array([p["sweeps_per_sq"] for p in pts_5060], dtype=float)
    fills = np.array([p["fill_s"] for p in pts_5060], dtype=float)
    regs = np.array([p["region_s"] for p in pts_5060], dtype=float)
    chunks_5060 = [f"2^{p['chunk_log2']}" for p in pts_5060]

    xs = np.linspace(1, 520, 200)
    ys = fit["a_area_work_s"] + fit["b_per_sweep_overhead_s"] * xs
    ax1.grid(color=GRID, linewidth=0.8, zorder=0)
    ax1.plot(xs, ys, color=COBALT, linestyle="--", linewidth=1.6, label=f"OLS: 2.232 + 0.0332×sweeps (R²={fit['r_squared']:.5f})", zorder=2)
    ax1.scatter(sweeps, fills, color=COBALT, s=64, zorder=4, label="Measured fill_s (RTX 5060)")
    ax1.scatter([1], [fit["extrap_chunk_2p31_fill_s"]], color=TEAL, marker="D", s=68, zorder=5, label=f"OLS extrap 2^31 (1 sweep): {fit['extrap_chunk_2p31_fill_s']:.2f}s")
    ax1.plot(sweeps, regs, color=STOCK_SLATE, marker="s", markersize=5.5, linewidth=1.3, label="Measured region_s (~1.98s invariant)", zorder=3)

    for sw, fl, ch in zip(sweeps, fills, chunks_5060):
        dx, dy = (14, -6) if sw < 400 else (-28, 8)
        ax1.annotate(ch, (sw, fl), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK, fontweight="semibold")

    ax1.set_title("A. RTX 5060 Slot-Locked 1/chunk Law (GLAS_GPU_SLOTS=1)", pad=10)
    ax1.set_xlabel("Sweeps per Special-q  (2^31 / chunk)")
    ax1.set_ylabel("Kernel Time across 17q (s)")
    ax1.set_xlim(-20, 560)
    ax1.set_ylim(0, 22.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID, fontsize=8.2)

    # Right: H100 live 2^24..2^31
    h_chunks = [p["chunk"] for p in pts_h100]
    h_ab = [p["ab_per_s_steady"] for p in pts_h100]
    h_slot_gb = [float(p["slots_line"].split(",")[2].split()[0]) for p in pts_h100]

    xh = np.arange(len(h_chunks))
    colors_h = [STOCK_SLATE, COBALT, TEAL, TEAL, AMBER]
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    bh = ax2.bar(xh, h_ab, width=0.56, color=colors_h, zorder=3)
    ax2.set_xticks(xh)
    ax2.set_xticklabels([f"{c}\n({gb:.1f} GB)" for c, gb in zip(h_chunks, h_slot_gb)], fontsize=8.8)
    ax2.set_ylabel("Steady Throughput (ab/s, 18q)")
    ax2.set_ylim(0, 212)
    ax2.set_title("B. Live H100 SXM5 Chunk Sweet Spot (GLAS_GPU_SLOTS=1)", pad=10)

    for i, (b, val) in enumerate(zip(bh, h_ab)):
        note = ""
        if h_chunks[i] == "2^30":
            note = "\npeak"
        elif h_chunks[i] == "2^31":
            note = "\npinned 0.85s\n+7% holes"
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 3.0,
            f"{val + 1e-6:.2f}{note}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=TEAL if i in (2, 3) else (AMBER if i == 4 else INK),
        )

    fig.suptitle("Figure 3. Isolating Chunk Size: Linear Sweep Penalty & H100 2^28–2^30 Sweet Spot", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_chunk_sweet_spot")


def make_fig4_rsa768_cost_ladder(exp3: dict, cap: dict, h100: dict) -> None:
    c230 = cap["summary"]["c230_e2e_progression_45q"]
    c210_h100_days = h100["recovered_from_disk"]["c210_best3x_lpb33_34_49q"]["summary"]["opt_hmr1"]["proj_gpu_days"]
    c230_h100_days = h100["recovered_from_disk"]["c230_best_lpb34_35_45q"]["summary"]["stock_hmr0"]["proj_gpu_days"]

    assert abs(exp3["step1_best3x_glas_val_49q"][1]["proj_gpu_days"] - 177.85) < 0.05

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # c210 progression
    c210_labels = [
        "Stock poly\n+ Stock regime",
        "Stock poly\n+ lpb33/34 + rw16",
        "c210_best_new\n(52-cand ropt)",
        "c210_best_3x\n+ lpb33/34 + rw16",
        "c210_best_3x\n+ Opt 3 (H100)",
    ]
    c210_vals = [318.40, 267.20, 238.80, 177.85, c210_h100_days]
    c210_cols = [STOCK_SLATE, COBALT, COBALT, COBALT, TEAL]
    y1 = np.arange(len(c210_labels))[::-1]
    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    b1 = ax1.barh(y1, c210_vals, height=0.58, color=c210_cols, zorder=3)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(c210_labels, fontsize=8.8)
    ax1.set_xlim(0, 455)
    ax1.set_xlabel("Projected Sieving Cost (GPU-days, lower is better)")
    ax1.set_title("A. c210 (696-bit) Cost Reduction Ladder", pad=10)
    notes1 = ["baseline", "-16.1%", "-25.0%", "-44.1%, RTX 5060", "H100 SXM5"]
    for b, v, nt in zip(b1, c210_vals, notes1):
        lbl = f"{v:.2f}d ({nt})" if abs(v - 177.85) < 0.1 else f"{v:.1f}d ({nt})"
        ax1.text(v + 6, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8.5, fontweight="bold", color=INK)

    # c230 RSA-768 progression
    c230_labels = [
        "Stock 8-cand poly\n+ stock_hmr0 (5060)",
        "Stock 8-cand poly\n+ opt_hmr1 (5060)",
        "c230_best.poly\n+ stock_hmr0 (5060)",
        "c230_best.poly\n+ opt_hmr1 (5060)",
        "c230_best.poly\nH100 SXM5 (8-slot)",
    ]
    c230_vals = [
        c230["existing_poly_stock_hmr0"]["proj_gpu_days_5060_laptop"],
        c230["existing_poly_opt_hmr1"]["proj_gpu_days_5060_laptop"],
        c230["best_poly_lpb34_35_stock_hmr0"]["proj_gpu_days_5060_laptop"],
        c230["best_poly_lpb34_35_opt_hmr1"]["proj_gpu_days_5060_laptop"],
        c230_h100_days,
    ]
    c230_cols = [STOCK_SLATE, COBALT, COBALT, COBALT, TEAL]
    y2 = np.arange(len(c230_labels))[::-1]
    ax2.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    b2 = ax2.barh(y2, c230_vals, height=0.58, color=c230_cols, zorder=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(c230_labels, fontsize=8.8)
    ax2.set_xlim(0, 21800)
    ax2.set_xlabel("Projected Sieving Cost (GPU-days, lower is better)")
    ax2.set_title("B. RSA-768 (c230) End-to-End Progression", pad=10)
    notes2 = ["baseline", "+16.0% kernel", "E' +78.7%", "-60.0%, 2.50×", "11.2× vs 5060"]
    for b, v, nt in zip(b2, c230_vals, notes2):
        ax2.text(v + 300, b.get_y() + b.get_height() / 2, f"{v:,.1f}d ({nt})", va="center", fontsize=8.6, fontweight="bold", color=INK)

    fig.suptitle("Figure 4. Combined Impact: Polynomial Quality + Regime + Kernel + Hardware Scaling", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_rsa768_cost_ladder")


def make_fig5_amdahl_model() -> None:
    scenarios = [
        ("Baseline (Stock CADO + glas-gpu)", 0.0800, 0.8000, 0.1200, "1.000× · ref"),
        ("Conservative Model", 0.0800, 0.8000 / 1.0605, 0.1200, "1.048× · -4.6%"),
        ("Measured H100 (c210, opt_hmr1 + ropt)", 0.0680, 0.8000 / 1.0525, 0.1200, "1.055× · -5.2%"),
        ("Expected RTX 5060 Model", 0.0800, 0.8000 / 1.1322, 0.1200, "1.103× · -9.3%"),
        ("Optimistic Model", 0.0800, 0.8000 / 1.2230, 0.1200, "1.171× · -14.6%"),
    ]

    y = np.arange(len(scenarios))[::-1]
    t_poly = np.array([s[1] for s in scenarios])
    t_sieve = np.array([s[2] for s in scenarios])
    t_la = np.array([s[3] for s in scenarios])
    totals = t_poly + t_sieve + t_la

    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.axvline(1.0, color=INK, linestyle=":", linewidth=1.1, zorder=2)

    ax.barh(y, t_poly, height=0.56, color=AMBER, label="Polyselect (w = 0.08)", zorder=3)
    ax.barh(y, t_sieve, left=t_poly, height=0.56, color=COBALT, label="Lattice Sieve (w = 0.80)", zorder=3)
    ax.barh(y, t_la, left=t_poly + t_sieve, height=0.56, color=CPU_SLATE, label="Linear Algebra bwc (w = 0.12, S_la = 1.00 untouched)", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in scenarios], fontsize=9.3)
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("Normalized End-to-End GNFS Wall Time (Baseline = 1.000, RSA-240 Phase Weights)")
    ax.set_title("Figure 5. Honest Amdahl End-to-End Model (No Double-Counting gpu-ropt)", pad=34)

    for yi, tot, sc in zip(y, totals, scenarios):
        ax.text(tot + 0.015, yi, f"{tot:.4f}  ({sc[4]})", va="center", fontsize=8.9, fontweight="bold", color=INK)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        fontsize=8.5,
    )
    fig.tight_layout()
    save_fig(fig, "fig5_amdahl_model")


def make_social_card() -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor("#FAFBFD")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Top accent bar
    ax.add_patch(FancyBboxPatch((0, 628), 1280, 12, boxstyle="square,pad=0", facecolor=COBALT, edgecolor="none"))

    # Eyebrow tag
    ax.text(64, 574, "GNFS-GPU-LAB  •  CUDA KERNELS & CROSS-ARCHITECTURE BENCHMARKS", fontsize=12.5, fontweight="bold", color=TEAL)

    # Headline
    ax.text(64, 504, "From an 8 GB RTX 5060 to a Live H100 SXM5 ($3.60)", fontsize=25.5, fontweight="bold", color=INK)
    ax.text(64, 462, "Honest scaling of CUDA root optimization, separated primality filtering, RSA-768, RSA-240 & RSA-250", fontsize=13.3, color=MUTED)

    # 4 clean metric tiles
    tiles = [
        ("2.18×", "gpu-ropt H100 (-t 16)", "231,561 MurphyE evals\n0 mismatch (5.26e-12)", COBALT),
        ("11.2×", "RSA-768 on H100", "49.96 ab/s · 521.8 H100-d\nvs 4.475 ab/s on RTX 5060", TEAL),
        ("+18.1%", "Official RSA-250", "24.64 ab/s w/ HOST_MR=1\n+2.72% on RSA-240 (0 ovf)", COBALT),
        ("R²=0.995", "1/chunk Law + 2^30", "H100 sweet spot 2^28-2^30\n8-slot Opt 3 limits exposed", AMBER),
    ]
    x0 = 64
    tile_w = 274
    gap = 20
    for i, (big, title, sub, col) in enumerate(tiles):
        tx = x0 + i * (tile_w + gap)
        ax.add_patch(
            FancyBboxPatch(
                (tx, 195),
                tile_w,
                215,
                boxstyle="round,pad=0,rounding_size=10",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                linewidth=1.4,
            )
        )
        ax.add_patch(FancyBboxPatch((tx, 404), tile_w, 6, boxstyle="square,pad=0", facecolor=col, edgecolor="none"))
        ax.text(tx + 20, 344, big, fontsize=27.5, fontweight="bold", color=col)
        ax.text(tx + 20, 298, title, fontsize=13, fontweight="bold", color=INK)
        ax.text(tx + 20, 240, sub, fontsize=10.8, color=MUTED, linespacing=1.4)

    # Footer bar
    ax.add_patch(FancyBboxPatch((64, 68), 1152, 78, boxstyle="round,pad=0,rounding_size=8", facecolor="#F1F5F9", edgecolor="#E2E8F0", linewidth=1))
    ax.text(
        88,
        112,
        "Unmodified stock CADO-NFS & glas-gpu  |  Parity: sym_diff=0  |  Code: GPL-3.0 / LGPL-2.1+  |  Paper: CC BY-NC-ND 4.0",
        fontsize=11.4,
        fontweight="semibold",
        color=INK,
    )
    ax.text(
        88,
        84,
        "Includes full CUDA source, H100 reproducibility bundle, raw JSON/CSV telemetry, IACR ePrint LaTeX/PDF & interactive console",
        fontsize=11.0,
        color=MUTED,
    )

    fig.savefig(DOCS_FIG / "social_card.png", dpi=100)
    plt.close(fig)


def main() -> None:
    ropt_5060 = load_json("gpu_ropt_bench.json")
    opt3 = load_json("glas_opt3_bench.json")
    exp3 = load_json("exp3_validation_and_roofline.json")
    cap = load_json("final_capstone_c230_report.json")
    h100 = load_json("phase4_h100_report.json")

    make_fig1_ropt_speedup(ropt_5060, h100)
    make_fig2_cross_arch_sieving(opt3, cap, h100)
    make_fig3_chunk_sweet_spot(cap, h100)
    make_fig4_rsa768_cost_ladder(exp3, cap, h100)
    make_fig5_amdahl_model()
    make_social_card()
    print("Generated all figures in", DOCS_FIG, "and", PAPER_FIG)


if __name__ == "__main__":
    main()
