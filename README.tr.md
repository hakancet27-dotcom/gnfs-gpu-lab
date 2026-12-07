> [English README](README.md) · [Interactive Essay](https://hakancet27-dotcom.github.io/gnfs-gpu-lab/) · [Preprint PDF](https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf)

# GNFS GPU Lab (`RTX 5060` CUDA Eleme, `gpu-ropt`, `glas-gpu-opt` & RSA-768 / RSA-896 Ar-Ge Konsolu)

Bu proje, buluta (`H100 / B200`) çıkmadan önce tüketici sınıfı **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, `sm_120`, CUDA 13.1)** + **WSL2 Ubuntu** ortamında CADO-NFS tabanlı **GNFS (General Number Field Sieve)** aşamalarını algoritmik ve donanım-bağımsız şekilde hızlandırmak ve ölçmek için geliştirilmiş tek-klasör kontrol merkezidir.

---

## 1. Hızlı Başlangıç

1. Masaüstündeki **`GNFS GPU Lab Arayuzu`** kısayoluna veya klasör içindeki **`Baslat_GNFS_GPU_Lab.bat`** dosyasına çift tıklayın.
2. Betik `127.0.0.1:8795` portunu kontrol eder; sunucu kapalıysa `python run.py` üzerinden başlatıp tarayıcıda `http://127.0.0.1:8795` adresini açar (açıksa doğrudan sekmeyi açar).
3. Konsol 6 sekmeden oluşur:
   - **Merdiven & VRAM:** `c150–c240` merdiven sonuçları, `glas-gpu` vs `las` CPU hızı ve native Windows 1 Hz `nvidia-smi.exe` VRAM kayıtları.
   - **Polinom & Murphy-E:** `.poly` kütüphanesi, canlı CADO `alpha` + Dickman-$\rho$ `MurphyE` hesaplayıcı ve `polyselect` iş başlatıcı.
   - **Q-Sampling:** Held-out $Q$-blok örnekleme çalıştırıcı (tek-GPU kilidiyle `glas-gpu` ve `las`).
   - **Bulut GPU:** `params.c*` parametre kataloğu ve `8G / 24G / 48G / 80G` VRAM uyumluluk haritası.
   - **Matematik & Modeller:** İnteraktif Dickman $\rho(u)$ ve VRAM duvarı simülatörleri.
   - **Çalışma Günlüğü:** `reports/` altındaki ham JSON/CSV verilerinden okunan **RSA-896 faz ilerleme çubuğu**, **bilimsel katkılarımız**, **testlerde yakalanan gizli bulgular**, **`glas-gpu-opt` Opt 3 tabloları**, **`c230` (RSA-768) uçtan uca sonuçları**, **chunk eğimi**, **Amdahl ağırlıklı H100/B200 modeli** ve canlı güncellenebilir **Bilimsel Makale (`reports/PAPER_DRAFT.md`)** okuyucusu (`/api/journal`).

---

## 2. Doğrulanmış Bilimsel Kazanımlar (Ölçüm Özeti)

*Ölçüm donanımı: NVIDIA GeForce RTX 5060 Laptop GPU (`26 SM`, `sm_120`, `100 KB SMEM/SM`, `32 MiB L2`, 8 GB GDDR7), CUDA 13.1, WSL2 Ubuntu.*

### A) Faz 0 — 8 GB Fiziksel VRAM Merdiveni (`c150–c240`)
- **`c150` – `c230` (RSA-768 dahil) 15/17 basamak `PASS`**, `0` overflow.
- **`c230` (RSA-768):** `glas-gpu` (`0.84 GB` boş VRAM headroom, `slot_need = 3.68 GB <= 3.68 GB` bütçe) tamamlandı.
- **`c190`:** `glas-gpu` = `2.796 ab/s` vs CPU `las` = `0.210 ab/s` (**`13.30×`** hızlanma).
- **`c240`:** `slot_need = 5.00 GB > budget = 3.21 GB` ile fiziksel 8 GB sınırı doğrulandı.

### B) Faz 1A & 1B — `glas-gpu` Rejim Ayarı + Polinom Stratejisi (`c210`, `c195`)
- **Rejim Ablasyonu (`reports/gpu_regime_bench_results.csv`):**
  - `GLAS_FILL_ROW_WINDOW=16` (`rw16`): `c210` üzerinde saf GPU hızını `102.21 -> 106.80 ab/s` (**`+4.5%`**) artırdı (`0` overflow).
  - `lpb=(33,34) + rw16`: `c210` tahmini süresini `318.4 -> 267.2 GPU-gün` (**`-16.1%`**) indirdi, hedef ilişki/matris boyutunu `%48.5` daralttı; `c195` (`VAL`) `102.4 -> 71.4 GPU-gün` (**`-30.3%`**).
- **Polinom Kalitesi (`reports/ropt_phase1_report.json`):**
  - Tek polinomda yüksek `-ropteffort` yerine `gps1` ile geniş aday havuzu (52 aday) + gerçek $E'$ sıralamasıyla `c210_best_new.poly` üretildi: **$E' = 3.4851 \times 10^{-9}$ (`+21.09%`)**, **$\text{MurphyE} = 2.2140 \times 10^{-9}$ (`+17.95%`)** → `238.8 GPU-gün` (`-25.0%`).

### C) Faz 2 — `gpu-ropt`: CUDA 1D Kök Eleme + Toplu `alpha` / `MurphyE` + `458`-Aday Platosu (`reports/gpu_ropt_bench.json`, `reports/exp3_validation_and_roofline.json`)
- **Matematiksel Parity (`GPU_ROPT_VERIFY=1`):**
  - 1D Kök Eleme: `64` blok, **`score_mismatch = 0`**, çıkış `MurphyE = 2.180e-09`.
  - Toplu `alpha` + `MurphyE`: **`57.366` değerlendirme**, **`mismatch = 0`**, **`max_rel_err = 1.873e-12`** (`%1.97` ramifiye asal için CPU Hanrot fallback).
- **8-Polinom Ablasyon (`true_best_0_8.polys`, `-t 8`):**
  - `effort=1`: CPU `118.31s` (`stage2: 112.49s`) → **Tam GPU `63.64s` (`1.86×` duvar, `14.98×` Stage-2: `7.51s`)**.
  - `effort=3`: CPU `180.29s` (`stage2: 133.24s`) → **Tam GPU `93.37s` (`1.93×` duvar, `16.35×` Stage-2: `8.15s`)**.
- **Eşit 60s Duvar Saati Yarışması (`all52_ranked.polys`, `-t 8 -ropteffort 1`):** Stok CPU **`0`** polinom vs **Tam GPU `gpu-ropt`: `6` polinom (`E' = 3.425e-09`)**.
- **`458`-Aday $E'$ Yakınsama Eğrisi & `c210_best_3x.poly`:**
  - Marjinaller: `+18.58% (1×→2×)` → `+4.23% (2×→3.87×)` → `+3.13% (3.87×→5×)` → `+0.55% (5×→458 aday, 4.493e-09)`.
  - **`c210_best_3x.poly` (`E' = 4.333e-09`) + `lpb(33,34)+rw16`:** `75.47 ab/s` → **`177.85 GPU-gün`** (stok `318.40`'a göre **`-%44.1`** maliyet düşüşü, `0` overflow).

### D) Faz 3 — `glas-gpu-opt` (Opt 3A/3B), Donanım Sınırları, Chunk Eğimi & `c230` (RSA-768) (`reports/glas_opt3_bench.json`, `reports/sonnet_3checks_report.json`, `reports/final_capstone_c230_report.json`)
- **Opt 3A & Opt 3B (`src/glas_opt/sieve_core_gpu_opt.cu` -> `glas-gpu-opt`, stok kodlara dokunulmadan):**
  - **Opt 3A (`resieve_small_kernel`):** SMEM row-offset + `nr*j0+pad` katlama ve tam 32-bit `v * qinv <= qmax` bölünebilirlik testi (**`1.50×–2.53×`** `resieve_s` hızlanması).
  - **Opt 3B (`filter_kernel` + ayrıştırılmış `filter_prime`):** Bekleyen primality adayları PCIe pinned bellek yerine VRAM'de `d_mr64` (`<2^63`), `d_mr96` (`[2^63, 2^96)`), `d_mr128` (`>=2^96`) kuyruklarına sıkıştırıldı ve 3 sıfır-sapmalı kernel ile çalıştırıldı (`filter` **`1.5×–2.4×`** hızlandı).
  - **Deterministik Parite (`-ncurves0 0 -ncurves1 0`, `GLAS_COFAC_ADAPT=0`):** `c195_low` (`80` ilişki) ve `c210_rw16_low` (`219` ilişki) için **`sym_diff = 0`, `cof_diff = (0, 0)`, `0` overflow**.
  - **4 Yönlü × 2 Tekrar (`49q`, `0` overflow):**
    - `c195_6slot` (`6 slot × 0.80 GB`): `opt_hmr1` **`75.28 ab/s` (`+%11.11`)**.
    - `c210_rw16` (CPU `facul` doygun): `opt_hmr0` **`119.84 ab/s` (`+%7.81`, `217.55 GPU-gün`)** — `HOST_MR=1` CPU'yu `84s → 106s` şişirdiği için GPU tarafı hızlı kaldı.
    - `c210_lpb33_34` (CPU boşluğu mevcut): `opt_hmr1` **`69.12 ab/s` (`+%7.88`, `194.19 GPU-gün`)**.
- **`sm_120` Donanım Sınırı & `GLAS_FILL_*` Platosu (`reports/sonnet_3checks_report.json`):**
  - `sm_120`: `MaxSharedMemoryPerMultiprocessor = 102,400 B` (`100 KB/SM`), `MaxThreadsPerSM = 1536`, `L2 = 32 MiB` — `region_kernel` (`76.528 KB` SMEM) tavanı tüketici `sm_120`'ye özgüdür (`H100/B200` `228 KB/SM`'e yerel `2 blok/SM` sığar).
  - 15 yerleşik `GLAS_FILL_*` / `GLAS_BUCKET_SLAB` düğmesi taramasında kalıcı `>= %2` ek kazanç çıkmadı (yerleşik ayarlar zaten platoda).
- **Slot-Sabitli 4 Noktalı Chunk Eğimi (`GLAS_GPU_SLOTS=1`, `c210_lpb33_34 low 17q`):**
  - `2^28` (`8` sweep): `fill 1.95s` (`81.78 ab/s`) → `2^26` (`32`): `3.26s` → `2^24` (`128`): `7.24s` → `2^22` (`512`): `19.04s` (`15.13 ab/s`), `region_s` sabit (`~1.98s`).
  - OLS uyumu: `fill_s = 2.2321 + 0.03318 × sweeps` (**`R^2 = 0.994972`**) → `2^31` (`1` sweep) / `2^24` (`128` sweep) = **`0.350×` (`-%65.0` fill süresi)**.
- **`c230` (RSA-768) Uçtan Uca Polinom + Kernel Doğrulaması (`reports/final_capstone_c230_report.json`):**
  - `gps1` (`258.81s`, `251` aday) + `gpu-ropt` → **`reports/c230_best.poly`**: **$E' = 2.1530 \times 10^{-11}$ (`+%78.68` vs `c230.poly` `1.2049e-11`)**, `algebraic_alpha = -10.499`.
  - **Tam `45q` (`low + mid + high`, `0 overflow`) Sonuçları (`lpb=34/35`):**
    - Stok `c230.poly` + `stock_hmr0`: `1.791 ab/s` (`14,556.8 GPU-gün`)
    - **`c230_best.poly` + `opt_hmr1` (`glas-gpu-opt`, `GLAS_FLT_HOST_MR=1`):** **`4.475 ab/s` (`2.50×` hızlanma)** → **`5,826.5 GPU-gün` (`-%60.0` maliyet düşüşü)**!

### E) Faz 4 — NVIDIA H100 SXM5 (80 GB HBM3, `sm_90`) Canlı Bulut Doğrulaması (`reports/phase4_h100_report.json`, `reports/h100_gpu_stage_stats.txt`)
- **Donanım & `sm_90` Parite:** `NVIDIA H100 80GB HBM3` (`132 SM`, `233,472 B` / ~228 KB SMEM/SM, `50 MiB L2`, `26 vCPU`, `221.2 GiB RAM`); `c210_best_3x` deterministik parite `stock=89`, `opt=89`, **`sym_diff=0`, `0 overflow`**.
- **`gpu-ropt` H100 (`true_best_0_8.polys`, `-t 16`):** `64` blok & `231.561` `MurphyE` değerlendirmesinde `0` uyuşmazlık (`max_rel_err=5.258e-12`); duvar saati `e1`: `109.86s -> 67.20s` (**`1.64×`**, `VERIFY=1` açık) ve **`e3`: `159.36s -> 73.15s` (`2.18×`)**.
- **`GLAS_GPU_SLOTS=1` Chunk Eğimi (`2^24..2^31`):** `2^24` (`4.36s`, `108.95 ab/s`) → `2^26` (`3.04s`) → **`2^28` (`2.68s`) / `2^30` (`2.66s`, `178.95 ab/s`)** en hızlı tatlı nokta; `2^31` (`2.85s`, `30.64 GB/slot`) `pinned 0.85s` + `%7.01` GPU boşluğu nedeniyle hafifçe yavaşladı.
- **Çok-Basamaklı H100 Eleme (`0 overflow`):**
  - `c210_best_3x` (`lpb=33/34`, `45q`, 2-tekrar): `stock_hmr0 = 156.99` → **`opt_hmr1 = 165.23 ab/s` (`+%5.25`, `81.24 H100-gün`)**.
  - `c230_best` (**RSA-768**, `45q`, `8 slot × 2^28`, 2-tekrar): **`49.96 ab/s` (`521.8 H100-gün`, RTX 5060'a göre `11.2×`)** — 8 eşzamanlı slotlu boru hattında `opt_hmr0` (`-1.3%`) kazanımı görülmedi.
  - Resmi **`RSA-240`** (`795-bit`, `10q`, `6 slot × 2^28`): `stock_hmr0 = 31.49` → **`opt_hmr0 = 32.35 ab/s` (`+%2.72`)**.
  - Resmi **`RSA-250`** (`829-bit`, `11q`, `6 slot × 2^28`): `stock_hmr0 = 20.86` → **`stock_hmr1 = 24.64 ab/s` (`+%18.12`)**, **`opt_hmr1 = 24.44 ab/s` (`+%17.19`)** (`HOST_MR=1` `filter` süresini `0.72s -> 0.24s` `3.0×` hızlandırdı).

### F) Amdahl Ağırlıklı H100/B200 & Rekabet Taşınabilirlik Modeli (Açık Aritmetik)

Olgun bir H100/B200 CADO-NFS + `glas-gpu` hattına kıyasla beklenen toplam uçtan uca hızlanma, **RSA-240 literatür referans faz ağırlıkları** ($w_{\text{poly}} = 0.08$, $w_{\text{sieve}} = 0.80$, $w_{\text{la}} = 0.12$) kullanılarak hesaplanır:

$$T_{\text{yeni}} = \frac{w_{\text{poly}}}{S_{\text{poly}}} + \frac{w_{\text{sieve}}}{s_{\text{opt3}} \cdot s_E \cdot s_{\text{reg}}} + \frac{w_{\text{la}}}{S_{\text{la}}}, \qquad \text{Hızlanma} = \frac{1}{T_{\text{yeni}}}$$

- **Çifte Sayım Yasağı:** `gpu-ropt` (`1.86×–1.93×` duvar hızlanması) ya sabit $T_{\text{poly}} = 0.08$ bütçesinde ~2× fazla aday tarayarak ek $s_E$ (%1–4) üretir, ya da $s_E = 1.00$ tutularak `ropt` duvar süresini kısaltır ($T_{\text{poly}} = 0.08 \cdot (0.5 + 0.5/1.89) = 0.0612$); ikisi aynı senaryoda birden sayılmaz. Lineer cebir (`bwc` / `lingen`) henüz hızlandırılmadığı için $S_{\text{la}} = 1.00$ alınır.

| Senaryo | Ağırlıklar (`P / E / LA`) | $s_{\text{opt3}}$ | $s_E$ | $s_{\text{reg}}$ | $T_{\text{poly}}$ | $S_{\text{sieve}}$ | $T_{\text{yeni}}$ | Maliyet Farkı | Toplam Hız |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Muhafazakâr** | `0.08 / 0.80 / 0.12` | `1.05` | `1.01` | `1.00` | `0.0800` | `1.0605` | `0.9544` | **`-%4.6`** | **`1.048×`** |
| **Beklenen (Orta)** | `0.08 / 0.80 / 0.12` | `1.11` | `1.02` | `1.00` | `0.0800` | `1.1322` | `0.9066` | **`-%9.3`** | **`1.103×`** |
| **İyimser** | `0.08 / 0.80 / 0.12` | `1.12` | `1.04` | `1.05` | `0.0800` | `1.2230` | `0.8541` | **`-%14.6`** | **`1.171×`** |
| *Duyarlılık: Süre Kısaltma* | `0.08 / 0.80 / 0.12` | `1.11` | `1.00` | `1.00` | `0.0612` | `1.1100` | `0.9019` | **`-%9.8`** | **`1.109×`** |
| *Duyarlılık: Büyük Eleme Payı* | `0.05 / 0.85 / 0.10` | `1.11` | `1.02` | `1.00` | `0.0500` | `1.1322` | `0.9008` | **`-%9.9`** | **`1.110×`** |

---

## 3. Dizin Yapısı

- `Baslat_GNFS_GPU_Lab.bat` & `run.py` — Masaüstü tek tık başlatıcı ve Uvicorn giriş noktası (`127.0.0.1:8795`)
- `app/` — FastAPI sunucusu (`server.py`), WSL2/native telemetri & `/api/journal` köprüsü (`wsl_bridge.py`), tek-GPU iş kuyruğu (`jobs.py`) ve `static/` (6 sekmeli HTML/CSS/JS arayüzü)
- `src/gpu_ropt/` — CUDA çekirdekleri (`gpu_ropt_sieve.{h,cu}`, `gpu_ropt_murphy.{h,cu}`) ve CADO entegrasyonu (`ropt_stage2_gpu.cpp`)
- `src/glas_opt/` — Optimize CUDA eleme çekirdeği (`sieve_core_gpu_opt.cu` — Opt 3A/3B)
- `scripts/` — Mikro-profil aracı (`ropt_stage2_prof.cpp`) ve yardımcılar
- `reports/` — Ham deney verileri, final raporlar ve canlı bilimsel makale (`phase4_h100_report.json`, `h100_gpu_stage_stats.txt`, `PAPER_DRAFT.md`, `final_capstone_c230_report.json`, `c230_best.poly`, `glas_opt3_bench.json`, `sonnet_3checks_report.json`, `exp3_validation_and_roofline.json`, `diag_decision_report.json`, `gpu_ropt_bench.{json,csv}`, `ropt_phase1_report.{json,csv}`, `gpu_regime_bench_results.{json,csv}`, `native_vram_ladder.csv`)

---

## 4. Derleme Talimatları (WSL2 Ubuntu + CUDA `sm_120`)

Stok CADO-NFS dosyalarına dokunmadan `/home/hakan/cado-nfs-gpu/gpu-siever/` içinde derlenir:

1. **`gpu-ropt` (`polyselect/`):**
```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -c gpu_ropt_sieve.cu -o gpu_ropt_sieve.o
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 -c gpu_ropt_murphy.cu -o gpu_ropt_murphy.o
```
Ardından `ropt_stage2_gpu.cpp`, CADO `polyselect_ropt.dir/*.o` nesneleri, `libpolyselect_common.so`, `libutils.so` ve `-lcudart` ile bağlanarak `gpu-ropt` üretilir.

2. **`glas-gpu-opt` (`src/sieve_core_gpu_opt.cu`):**
```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 --extended-lambda -c -o sieve_core_gpu_opt.o src/sieve_core_gpu_opt.cu
```
Ardından `src/glas.cpp`, `src/sieve_core_cpu.cpp`, `sieve_core_gpu_opt.o`, `facul.dir/*.o`, `-lutils -lgmp -lpthread -fopenmp -lcudart` ile bağlanarak `glas-gpu-opt` üretilir.

---

## 5. RSA-896 (`c270`) Yol Haritası Durumu

- **Faz 0–4 (`5 / 5 Faz`, %100 Tamamlandı):**
  - 8 GB VRAM merdiveni (`c150–c230` PASS), `c210` `-44.1%` (`177.85 GPU-gün`), `gpu-ropt` (`15.0×–16.3×` Stage-2), `glas-gpu-opt` Opt 3A/3B (`+%7.8`–`+%16.0`), `sm_120` donanım & `R^2=0.995` chunk eğimi kanıtı, **`c230` (RSA-768) `-%60.0`** ve **Faz 4 H100 SXM5 canlı doğrulaması** (`sm_90` `sym_diff=0`, `gpu-ropt 2.18×`, `RSA-768 521.8 H100-gün [11.2×]`, resmi `RSA-240 +2.72%`, resmi `RSA-250 +18.1% HOST_MR`).
- **Sonraki Büyük Ar-Ge Hedefleri:** `fill_kernel` bellek/bucket yeniden tasarımı, `GPU-ECM / facul` hızlandırma ve `bwc` GF(2) CUDA SpMV (`S_la > 1.00`).
