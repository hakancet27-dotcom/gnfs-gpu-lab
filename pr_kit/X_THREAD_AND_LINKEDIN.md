# Social Launch Copy: X (Twitter) Thread & LinkedIn Posts

---

## X (Twitter) Thread (5 Posts — Attach Specified Figures)

### Tweet 1 *(Attach `docs/figures/fig2_cross_arch_sieving.png`)*
We spent months engineering GPU GNFS optimizations on an 8 GB RTX 5060 Laptop GPU — then spent $3.60 to test every single hypothesis live on an NVIDIA H100 SXM5 across RSA-768, official RSA-240 & RSA-250.

Here is what scaled, what didn't, and raw benchmarks (🧵 1/5):

https://hakancet27-dotcom.github.io/gnfs-gpu-lab/

### Tweet 2 *(Attach `docs/figures/fig1_ropt_speedup.png`)*
Big unambiguous win: `gpu-ropt` (CUDA 1D root sieving + batched Murphy-E for CADO-NFS).

Stage-2 root sieving is 100% 1D (`max_len_A=1`) and 98.03% of primes <= 2000 are unramified.
- RTX 5060 (`-t 8`): 1.93x wall (16.35x Stage-2)
- H100 SXM5 (`-t 16`): **2.18x wall** (`159.36s -> 73.15s`), **0 mismatch over 231,561 Murphy-E evals** (2/5)

### Tweet 3 *(Attach `docs/figures/fig3_chunk_sweet_spot.png`)*
Cross-architecture lessons in lattice sieving (`glas-gpu-opt`, zero-overflow deterministic parity on both `sm_120` and `sm_90`):
- H100 hits **49.96 ab/s** on RSA-768 (`11.2x` vs RTX 5060)
- `GLAS_FLT_HOST_MR=1` boosts official RSA-250 **+18.12%** (`24.64 ab/s`, filter 3.0x faster)
- `GLAS_GPU_SLOTS=1` chunk sweeps peak cleanly at **`2^28–2^30`** (178.95 ab/s) before `2^31` stalls (3/5)

### Tweet 4 *(Attach `docs/figures/fig5_amdahl_model.png`)*
What *didn't* transfer naively: 8-slot H100 stream concurrency masks short `resieve/filter` savings behind `fill + region`, exposing host sync overhead in Opt 3B (`-1.3%` on 8-slot `c230`).

With strict no-double-counting Amdahl accounting: **-9.3%** consumer GPU gain vs **-5.2%** (`1.055x`) verified on H100 `c210/RSA-240`. (4/5)

### Tweet 5
Everything is open (`GPL-3.0 / LGPL-2.1+` code & `CC BY-NC-ND 4.0` paper, leaving upstream `cado-nfs-public` unmodified): CUDA sources, H100 reproducibility bundle, raw JSON/TXT logs, interactive FastAPI lab console, and our 6-page preprint PDF.

Repo: https://github.com/hakancet27-dotcom/gnfs-gpu-lab
Writeup: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
PDF: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf (5/5)

---

## LinkedIn Launch Post (English Version)

I just published **GNFS-GPU-Lab**, an open-source systems and cryptography benchmark tracking how CUDA optimizations for CADO-NFS's General Number Field Sieve (GNFS) transfer from an **8 GB consumer RTX 5060 Laptop GPU (`sm_120`)** to a live **NVIDIA H100 80 GB SXM5 (`sm_90`)** across RSA-768, official RSA-240, and official RSA-250 ($3.60 total cloud validation).

**Key measured outcomes (zero overflows, unmodified upstream baselines):**
- **`gpu-ropt` (CUDA 1D root sieve + batched Murphy-E):** Verified `0` mismatches across `231,561` Murphy-E evaluations (`max_rel_err = 5.258e-12`), speeding up 8-polynomial `-ropteffort 3` by **1.93x** on RTX 5060 (`-t 8`) and **2.18x** on H100 (`-t 16`, `159.36s -> 73.15s`).
- **`glas-gpu-opt` & Cross-Architecture Reality:** 32-bit `qinv` resieving and separated VRAM primality queues passed deterministic parity (`sym_diff=0`) on both `sm_120` and `sm_90`, lifting throughput **+7.88% to +14.63%** on RTX 5060, **+5.25%** on H100 `c210` (`165.23 ab/s`), and **+2.72%** on official `RSA-240` (`32.35 ab/s`). Under 8-slot H100 `c230` (`49.96 ab/s`, `11.2x` vs 5060), overlapping CUDA streams exposed Opt 3B's host synchronization cost—while enabling host primality offloading lifted official `RSA-250` by **+18.12%** (`24.64 ab/s`).
- **Chunk Scaling Law:** Slot-locked sweeps (`R^2 = 0.99497`) and live H100 `2^24..2^31` runs established `2^28–2^30` as H100's practical throughput peak (`178.95 ab/s`).

Full technical essay: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
GitHub repository (CUDA code, H100 scripts, raw data & preprint PDF): https://github.com/hakancet27-dotcom/gnfs-gpu-lab

---

## LinkedIn Lansman Gönderisi (Türkçe Versiyon)

8 GB'lık tek bir tüketici GPU'sunda (**RTX 5060 Laptop, `sm_120`**) geliştirdiğim CADO-NFS tabanlı **GNFS GPU** optimizasyonlarını yalnızca **$3.60** bulut maliyetiyle canlı bir **NVIDIA H100 80 GB SXM5 (`sm_90`)** üzerinde **RSA-768**, resmi **RSA-240** ve resmi **RSA-250** basamaklarında doğruladığım **GNFS-GPU-Lab** projesini açık kaynak olarak yayınladım.

**Öne çıkan, ham loglarla doğrulanmış sonuçlar (`0 overflow`, stok kodlara dokunulmadan):**
- **`gpu-ropt` (CUDA 1D kök eleme + toplu Murphy-E):** H100'de `231.561` Murphy-E değerlendirmesinde **`0` uyuşmazlık** (`max_rel_err = 5.258e-12`) ile CPU'ya karşı (`-t 16`) **2.18x** duvar hızlanması (`159.36s -> 73.15s`; RTX 5060'ta **1.93x**).
- **Çapraz Mimari Taşınabilirlik (`glas-gpu-opt`):** Hem `sm_120` hem `sm_90`'da sıfır fark deterministik parite (`sym_diff = 0`) ile RTX 5060'ta **+%7.88–14.63**, H100'de `c210` üzerinde **+%5.25** (`165.23 ab/s`) ve resmi **RSA-240**'ta **+%2.72** (`32.35 ab/s`) kazanç elde edildi.
- **RSA-768, RSA-250 ve Dürüst Sınırlar:** H100 üzerinde **RSA-768 `49.96 ab/s` (`521.8 H100-gün`, RTX 5060'a göre `11.2x`)**, resmi **RSA-250** ise `GLAS_FLT_HOST_MR=1` ile **+%18.12 (`24.64 ab/s`)** hızlandı. 8 eşzamanlı slotlu H100 `c230` testinde akış çakışmasının `Opt 3B` senkronizasyon maliyetini nasıl etkilediğini ve `2^28–2^30` chunk tatlı noktasını şeffaf biçimde paylaştık.

İngilizce teknik makale ve grafikler: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
GitHub reposu (CUDA kaynakları, H100 test paketi, ham JSON/TXT verileri ve PDF baskı): https://github.com/hakancet27-dotcom/gnfs-gpu-lab
