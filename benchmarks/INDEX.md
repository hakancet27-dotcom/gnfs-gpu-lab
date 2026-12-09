# Benchmarks

Raw-data archive for the GNFS-GPU-Lab measurements. Each subdirectory holds the lightweight audit trail (`run.log`, `info.txt`, `FACTORS.txt`, selected `.poly`, `thermal.log` where available) — bulk relation/matrix files are intentionally excluded.

| Directory | Content |
|---|---|
| [`rsa120/`](rsa120/SUMMARY.md) | **End-to-end RSA-120 verification** (real RSA Factoring Challenge number): CPU baseline vs GPU full pipeline (median of 3) vs controlled same-polynomial run. 2.38× total, ~2.46× pure sieving engine, polynomial contribution isolated. |
| [`c115-variance/`](c115-variance/META.md) | Five-run variance study on the same 115-digit input: ±10–15% spread, six eliminated hypotheses (bucket overflow, ECM seed, polynomial identity, thermals, host saturation), methodology rules (median-of-3). |

Earlier stage-level benchmarks (polyselect/gpu-ropt/las microbenchmarks, RTX 5060 c150–c190 ladder, H100 phase-4) live under `reports/` and `phase4_h100/` as JSON/CSV summaries.

**Hardware context for all data below:** single laptop, NVIDIA RTX 5060 Laptop (8 GB VRAM), 24 threads, WSL2 — unless a directory says otherwise (e.g. `phase4_h100/`).
