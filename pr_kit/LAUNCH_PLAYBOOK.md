# GNFS-GPU-Lab Launch Playbook (5-Minute Go-Live Sequence)

Follow this order so every public link resolves cleanly when technical readers click through.

---

## Step 1 — Push Local Git Repo to GitHub (Public)

Your local repository at `GNFS-GPU-Lab` is already initialized and cleanly committed on `main` (with `.gitignore` excluding logs, tarballs, build caches, and private runtime state).

1. Create a new public GitHub repository (e.g. `gnfs-gpu-lab`) under your account — do **not** initialize with README/LICENSE (both already exist locally).
2. Connect and push:
```bash
git remote add origin https://github.com/hakancet27-dotcom/gnfs-gpu-lab.git
git push -u origin main
```
3. Under GitHub **Settings -> Social preview**, upload `docs/figures/social_card.png` (1280x640) so links to GitHub render the summary card automatically.
4. Set GitHub repository **Topics**: `cuda`, `gnfs`, `cado-nfs`, `number-theory`, `cryptography`, `rsa`, `h100`, `gpu-computing`.

---

## Step 2 — Enable GitHub Pages (`https://hakancet27-dotcom.github.io/gnfs-gpu-lab/`)

1. Go to GitHub **Settings -> Pages**.
2. Set **Source**: `Deploy from a branch`.
3. Set **Branch**: `main`, folder: `/docs`, click **Save**.
4. Verify `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/` renders the essay, SVG figures, and `https://github.com/hakancet27-dotcom/gnfs-gpu-lab` / PDF links cleanly (takes ~60 seconds).

---

## Step 3 — Submit Preprint to IACR ePrint Archive (`<EPRINT_URL>`)

1. Use the exact metadata and checklist in `pr_kit/IACR_EPRINT_SUBMISSION.md`.
2. Upload the LaTeX bundle from `paper/` (`gnfs_gpu_cross_arch.tex`, `references.bib`, `figures/fig1_ropt_speedup.pdf` .. `fig5_amdahl_model.pdf`) OR upload `paper/gnfs_gpu_cross_arch.pdf` directly as fallback.
3. Wait for approval (typically 1–3 business days) to get your permanent `https://eprint.iacr.org/2026/...` URL before updating citations, OR launch GitHub + Pages + Show HN immediately pointing to `paper/gnfs_gpu_cross_arch.pdf` on GitHub and append the ePrint ID once assigned.

---

## Step 4 — Replace Placeholders Before Pasting

In `SHOW_HN.md`, `UPSTREAM_PR_GPU_ROPT.md`, `REDDIT_CUDA_CRYPTO.md`, and `X_THREAD_AND_LINKEDIN.md`, replace:
- `https://github.com/hakancet27-dotcom/gnfs-gpu-lab` -> `https://github.com/hakancet27-dotcom/gnfs-gpu-lab`
- `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/` -> `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/`
- `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf` -> `https://github.com/hakancet27-dotcom/gnfs-gpu-lab/blob/main/paper/gnfs_gpu_cross_arch.pdf` (or `<EPRINT_URL>`)

---

## Step 5 — Optimal Launch Sequence & Timing

- **Best window:** Tuesday–Thursday, **16:00–17:30 TRT (09:00–10:30 US Eastern)**.
- **Posting order (same day, spaced cleanly):**
  1. **Hacker News (`Show HN`)** pointing to `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/` + post the prepared author first comment within 60 seconds.
  2. **`cognition-research/cado-nfs-public`** Issue/Discussion (`UPSTREAM_PR_GPU_ROPT.md`) focused on `gpu-ropt` (cleanest unambiguous `2.18x` H100 contribution).
  3. **`r/CUDA`** and **`r/crypto`** (separate tailored posts from `REDDIT_CUDA_CRYPTO.md`, spaced by a few hours).
  4. **X (Twitter)** 5-post visual thread attaching `fig1`..`fig4` + **LinkedIn** portfolio summary.

---

## Step 6 — Answering Hard Technical Questions Honestly

- *"Does this break RSA-768 / RSA-2048?"* -> **No.** Current throughput on a single H100 SXM5 is `49.96 ab/s` (`~521.8 H100-days` for `c230` sieving alone, excluding `bwc` linear algebra). This is an open engineering & cross-architecture profiling study atop `cado-nfs-public`, not a cryptanalytic break.
- *"Why did Opt 3 shrink on 8-slot H100 `c230`?"* -> Directly answer from `reports/h100_gpu_stage_stats.txt`: under 8 concurrent CUDA streams on 132 SMs, short `resieve/filter` execution overlaps behind `fill` (1.55–1.73s) + `region` (0.55s) streams, so Opt 3B's `d_mr_cnt` host copyback adds stream-sync overhead (`-1.30%` on `c230`, `-4.07%` on `RSA-250`). Replacing that host copyback with device-side kernel launch / warp compaction is a clear Phase 5 fix.
- *"Why no `ncu` kernel counters?"* -> Be transparent: `ncu` caused `DPC_WATCHDOG_VIOLATION` under VBS+WSL2 on Windows locally, and the rented Lambda Stack 24.04 image lacked the `ncu` binary (`no_ncu_binary` recorded in `phase4_h100_report.json`), so stage analysis relies on `GLAS_GPU_STATS=1`.
