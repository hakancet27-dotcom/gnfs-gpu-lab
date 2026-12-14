# Tüketici Sınıfı GPU Üzerinde Donanımdan Bağımsız GNFS Hızlandırma: Kök Eleme, Ayrıştırılmış Primality Çekirdeği, Bellek Çerçeveleme Yasası ve RSA-768 Doğrulaması

> **Sürüm:** v2.0 (Faz 0–5 Tamamlandı — RTX 5060 + H100 + L4 + A100 c150 FF Doğrulamalı) · **Son Güncelleme:** 2026-12-14 · **Donanım:** NVIDIA RTX 5060 (`sm_120`), L4 (`sm_89`), A100-40GB/80GB (`sm_80`) & H100 SXM5 (`sm_90`) · **Durum:** 4-mimari evrensel paket + tek-GPU `bwc-gpu` & FactorDB `c150 FF` doğrulandı

## Özet (Abstract)

Genel Sayı Cismi Elemesi (GNFS), büyük yarı-asalların çarpanlarına ayrılmasında Polinom Seçimi, Kafes Elemesi (*Lattice Sieving*) ve Blok Wiedemann Lineer Cebir aşamalarından oluşan yüksek maliyetli bir hesaplama hattıdır. Bu çalışma, önce **tek bir tüketici sınıfı NVIDIA GeForce RTX 5060 Laptop GPU (8 GB GDDR7, `sm_120`, 26 SM)** üzerinde donanımdan bağımsız algoritmik hızlanma ve ölçeklenebilirlik kanıtı geliştirmiş, ardından **NVIDIA H100 80GB HBM3 SXM5 (`sm_90`, 132 SM, 228 KB/SM, 26 vCPU)** üzerinde resmi RSA-240 ve RSA-250 dahil tüm yığını canlı olarak doğrulamıştır. Stok CADO-NFS ve `glas-gpu` ikili dosyalarına hiç dokunulmadan, yan motorlar olarak geliştirilen **`gpu-ropt`** (CUDA 1D kök eleme + toplu `alpha` ve Dickman-$\rho$ `MurphyE`) ve **`glas-gpu-opt`** (Opt 3A: paylaşımlı bellekli 32-bit `qinv` ters elemesi; Opt 3B: VRAM sıkıştırmalı `d_mr64/96/128` sıfır-sapmalı primality çekirdeği) ile hem doğruluk paritesi hem de uçtan uca maliyet düşüşü ölçülmüştür.

Elde edilen başlıca deneysel sonuçlar şunlardır: (1) RTX 5060 8 GB VRAM merdiveninde `c150`'den **`c230` (RSA-768)** basamağına kadar 15/17 basamak `0` taşma (*overflow*) ile başarıyla elenmiştir (`c190` GPU `2.796` vs CPU `las` `0.210 ab/s = 13.30×`); (2) **`gpu-ropt`**, RTX 5060'ta `57.366` (`1.873e-12` hata) ve H100'de `231.561` `MurphyE` değerlendirmesinde CPU ile `0` uyuşmazlık (`max_rel_err = 5.258e-12`) koruyarak `e3` duvar saati süresini RTX 5060'ta **`1.93×`**, H100 (16 çekirdek CPU'ya karşı)'de **`2.18×`** (`159.36 s -> 73.15 s`) hızlandırmıştır; (3) **`458`-adaylık `c210` havuzunda** $E'$ platosu haritalanmış (`c210_best_3x -%44.1`) ve **`c230` (RSA-768)** maliyeti `c230_best.poly` (`E' +78.68%`) + `glas-gpu-opt` ile RTX 5060'ta `14,556.8 -> 5,826.5 GPU-gün` (`-%60.0`) indirilmiştir; (4) **`glas-gpu-opt`**, hem `sm_120` hem `sm_90`'da (`89=89`) `0` fark pariteyle çalışmış; H100'de `c210` (`45q`) üzerinde **`+%5.25` (`165.23 ab/s`)**, resmi **`RSA-240` (`795-bit`)** üzerinde **`+%2.72` (`32.35 ab/s`)** hız kazandırmış, **`RSA-768`** hızı H100'de **`49.96 ab/s` (`521.8 H100-gün`, RTX 5060'a göre `11.2×`)** ölçülmüş ve resmi **`RSA-250` (`829-bit`)** üzerinde `HOST_MR=1` ile **`24.64 ab/s` (`+%18.12`, duvar `18.16 s -> 10.59 s`)** elde edilmiştir; (5) H100 üzerindeki canlı **`GLAS_GPU_SLOTS=1` (`2^24..2^31`)** ve 8-slot akış ölçümleri, `2^28–2^30` aralığının H100 tatlı noktası olduğunu ve çoklu-slot paralelliğinde `Opt 3B`'nin senkronizasyon maliyetinin gelecekte cihaz-içi kuyruklamayla çözülmesi gerektiğini nesnel biçimde ortaya koymuştur.

---

## 1. Giriş ve Problem Tanımı

Büyük tam sayı çarpanlarına ayırma problemlerinde (RSA-768, RSA-240/250 ve hedef RSA-896 / `c270`), General Number Field Sieve (GNFS) toplam maliyetinin baskın bölümü üç ardışık aşamaya dağılır: (1) düşük $E'$ değerine ve yüksek ortalama $p$-kök projeksiyonuna (`alpha`) sahip polinom çifti $(f, g)$ seçimi, (2) iki cebirsel/rasyonel faktör tabanına göre milyonlarca özel-$q$ alt kafesinde pürüzsüz (*smooth*) $(a,b)$ ikilisi aranması (kafes elemesi), ve (3) elde edilen seyrek GF(2) matrisinin Blok Wiedemann (`bwc`) ve `lingen` ile çekirdek uzayının bulunması.

Bulut ortamında onlarca veya yüzlerce H100/B200 GPU saati kiralamadan önce yanıtlanması gereken temel bilimsel soru şudur: **Kaba kuvvet donanım eklemek yerine, tek bir kısıtlı (8 GB) tüketici GPU'su üzerinde donanımdan bağımsız kod, CUDA çekirdeği ve rejim tasarımı ile ne kadar gerçek ve doğrulanabilir hızlanma kanıtlanabilir?** Aynı derecede kritik ikinci kural ise, stok ham bir taban çizgisine karşı kazanılan polinom sıçraması (örneğin ham 8-adaylı bir `c230.poly` dosyasının iyileştirilmesi) ile olgunlaşmış üretim hatlarına karşı taşınabilir algoritma avantajının birbirine karıştırılmamasıdır.

Bu makale, Faz 0'dan Faz 3'e kadar yürütülen deneylerin donanım karakterizasyonunu, parite protokollerini, çekirdek tasarımlarını, gizli darboğaz keşiflerini ve açık Amdahl aritmetiğini tekrarlanabilir biçimde belgelemektedir.

---

## 2. Deney Düzeneği, Donanım Karakterizasyonu ve Parite Metodolojisi

Tüm ölçümler native Windows 11 ana makinesi (1 Hz `nvidia-smi.exe` telemetrisi) ve WSL2 Ubuntu ortamında CUDA Toolkit `13.1` (`nvcc -O3 -std=c++17 -arch=sm_120`) ile gerçekleştirilmiştir. Yerel `libcudart.so` (`cudaGetDeviceProperties`) sorgusu ile doğrulanan tüketici GPU mimarisi aşağıdadır:

| Donanım / Mimari Özelliği | Ölçülen Değer (`RTX 5060 Laptop`) | Bulut Referansı (`H100 / B200` Karşılaştırma Bağlamı) |
| :--- | :--- | :--- |
| Hesaplama Yeteneği (*Arch*) | `sm_120` (`26 SM`) | `sm_90` / `sm_100` |
| SM Başına Maks. İş Parçacığı | `1,536 threads/SM` | `2,048 threads/SM` |
| SM Başına Paylaşımlı Bellek (`SMEM`) | `102,400 B` (`100 KB/SM`) | `228 KB/SM` |
| Blok Başına Opt-in / Ayrılmış SMEM | `101,376 B` / `1,024 B` | Yüksek opt-in tavanı |
| L2 Önbellek Boyutu | `33,554,432 B` (`32 MiB`) | `50–96+ MiB` |
| Bellek Veri Yolu & Saat Hızı | `128-bit GDDR7 @ 12,001 MHz` | HBM3 / HBM3e |
| Çekirdek Saat Hızı & Kullanılabilir VRAM | `1,455 MHz` · `6.868 / 7.960 GiB` | `80–192 GiB` HBM |

### Deneysel Değişmezler ve Protokol

1. **Stok İkili Değişmezliği:** Orijinal CADO-NFS kaynakları ve stok `/home/hakan/cado-nfs-gpu/gpu-siever/glas-gpu` ikilisi hiç değiştirilmemiştir. Tüm iyileştirmeler yan ikili dosyalar (`gpu-ropt` ve `glas-gpu-opt`) üzerinden yapılmış ve stok ikiliye karşı doğrudan kıyaslanmıştır.
2. **Matematiksel ve Deterministik Parite:**
   - Polinom motorunda (`gpu-ropt`) `GPU_ROPT_VERIFY=1` bayrağıyla her 1D eleme bloğu ve her `MurphyE` değeri stok CPU `polyselect_ropt` ile bit-düzeyinde/göreli-hata eşiğinde karşılaştırılmıştır.
   - Kafes elemesinde (`glas-gpu-opt`) `glas.cpp` içindeki uyarlamalı GPU ECM kuyruğu (`device_route`) parite gürültüsünü önlemek üzere CADO'nun resmi bayrağı olan **`GLAS_COFAC_ADAPT=0 -ncurves0 0 -ncurves1 0`** ile sabitlenerek sembolik (`sym_diff`) ve kofaktör (`cof_diff`) eşitliği doğrulanmıştır.
3. **Termal Dengeleme ve Q-Örnekleme:** Çoklu konfigürasyon kıyaslamalarında (Opt 3A/3B) dizüstü bilgisayar termal kısılmasını ortadan kaldırmak için **4 yönlü × 2 tekrarlı ters sıralı (*interleaved A→B→C→D, D→C→B→A*)** protokol uygulanmıştır. Uzun eleme koşularının proje maliyeti `low / mid / high` held-out $Q$-blok örneklemesi (`17q`, `45q` veya `49q`) ve hedef ilişki sayısı üzerinden GPU-gün cinsinden hesaplanmıştır.

---

## 3. Faz 0 ve Faz 1: 8 GB VRAM Merdiveni, Rejim Ablasyonu ve Aday Havuzu Platosu

### 3.1. `c150–c240` Fiziksel VRAM Merdiveni

İlk aşamada `glas-gpu` ikilisinin 8 GB VRAM bütçesi altında hangi basamağa kadar taşmasız (*0 overflow*) çalışabildiği test edilmiştir:

- **`c150` – `c230` (RSA-768 dahil): 15/17 basamak `PASS`, `0` overflow.**
- **`c190` CPU vs GPU Karşılaştırması:** Aynı özel-$q$ kümesinde GPU `glas-gpu` **`2.796 ab/s`**, çok çekirdekli CPU `las` **`0.210 ab/s`** ölçüldü (**`13.30×` GPU hızlanması**).
- **`c230` (RSA-768):** `slot_need = 3.68 GB <= 3.68 GB` bütçesi ve `0.84 GB` boş VRAM payı (*headroom*) ile başarıyla geçti.
- **`c240` Fiziksel Sınırı:** `slot_need = 5.00 GB > budget = 3.21 GB` koşulunda 8 GB kartın fiziksel sınırı kesin olarak tespit edildi.

### 3.2. Gizli Parametre Arızaları (`lambda0` Taşması ve `lim1` Kırılma Eşiği)

Testlerde VRAM yetersizliği sanılan iki kritik performans/kararlılık düşüşünün parametre kaynaklı olduğu keşfedildi:

- **`c195` `lambda0` Taşması (BULGU-05):** Stok `lambda0 = 2.96` ayarı özel-$q$ başına 2,53 milyon aday üreterek CPU kofaktörizasyon (`facul`) tamponunda **`overflow = 9` (`157 s`)** arızasına yol açıyordu. `lam0 = 2.44 + A28` ayarına çekildiğinde aday seli kesildi (`overflow = 0`, `2.91 s`) ve tahmini maliyet **`102.4 -> 71.4 GPU-gün` (`-%30.3`)** düştü.
- **`c210` `lim1 = 260M` Chunk Çöküşü (BULGU-06):** Faktör tabanını fazla daraltmak (`lim1 = 380M -> 260M`), `glas-gpu` bellek planlayıcısını `chunk 2^28` (1 slot) modundan çok parçalı `chunk 2^23` (6 slot) moduna düşürerek hızı **`100.7 -> 27.2 ab/s`** (**`3.8×` kayıp**) seviyesine çökertti.

### 3.3. `c210` Rejim + Polinom Merdiveni ve `458`-Aday $E'$ Platosu

66 koşuluk rejim matrisinde (`reports/gpu_regime_bench_results.csv`) ve aday genişletme deneylerinde (`reports/ropt_phase1_report.json`, `reports/exp3_validation_and_roofline.json`) `c210` maliyeti aşamalı olarak yarıya yakın düşürüldü:

| Yapılandırma (`c210`) | `E'` Değeri | Eleme Hızı (GPU / Steady) | Proj. Maliyet (GPU-Gün) | Kümülatif Kazanç / Not |
| :--- | :--- | :--- | :--- | :--- |
| Stok Polinom + Stok Rejim | `2.878e-09` | `102.21 / 81.88 ab/s` | `318.40` | Taban çizgisi |
| Stok Polinom + `GLAS_FILL_ROW_WINDOW=16` (`rw16`) | `2.878e-09` | `106.80 ab/s` (GPU) | `—` (`+4.5%` GPU) | Çekirdek bellek penceresi kazancı |
| Stok Polinom + `lpb=(33,34) + rw16` | `2.878e-09` | `—` | `267.2` | **`-%16.1`** maliyet, **`-%48.5`** matris boyutu |
| `c210_best_new.poly` (52 aday `gps1+ropt`) | `3.485e-09` (`+21.09%`) | `—` | `238.8` | **`-%25.0`** (`MurphyE +17.95%`) |
| **`c210_best_3x.poly` + `lpb(33,34)+rw16`** | **`4.333e-09` (`+50.6%`)** | **`75.47 ab/s`** | **`177.85`** | **`-%44.1`** (`0` overflow) |

Aday havuzunun `gps1` (`ad=60..14460`) ile `458` adaya genişletilmesinde $E'$ azalan verim yasası doğrulandı: `1× → 2×` adımında **`+%18.58`**, `2× → 3.87×` adımında **`+%4.23`**, `3.87× → 5×` adımında **`+%3.13`** ve `5× → 458` adayda yalnızca **`+%0.55`** (`4.493e-09` plato). Bu bulgu, polinom arama bütçesinin nerede kesileceğini nesnel olarak sabitlemiştir.

---

## 4. Faz 2: `gpu-ropt` — CUDA 1D Kök Eleme ve Toplu `alpha` / `MurphyE`

CADO-NFS'in `polyselect_ropt` aracı üzerine yazılan mikro-profil aracı (`ropt-prof`), derece-6 `c210` polinomlarında iki beklenmedik yapısal gerçek ortaya çıkardı:

1. **Eleme %100 Tek Boyutludur (BULGU-01):** `Stage-2` ve `TUNE` içindeki kök elemesi `i` ekseni boyunca hiç genişlemeden (`max_len_A = 1`, `max_len_B = 8,388,609`) tamamen 1D `v` ($j$) ekseninde akmaktadır. Bu keşif, tüm 1D alt kafes bloklarının `33.8 KB` paylaşımlı bellek (*SMEM*) içine sığdırılabilmesini sağlamıştır (`gpu_ropt_sieve.cu`).
2. **Sürenin %87.7'si `TUNE` İçindeydi (BULGU-02) ve Asalların %98'i Ramifiye Değildi (BULGU-03):** `STAGE2` toplam sürenin yalnızca `%12.3`'ünü (`13.58 s`), `TUNE` fazındaki eleme + `print_poly_fg` (`alpha`/`MurphyE`) ise `%87.7`'sini (`96.55 s`, tek başına `MurphyE %33.1`) tüketiyordu. `p <= 2000` (303 asal) için GPU üzerinde $\mathbb{F}_p[x]$ polinom `gcd(f, f') mod p` testi yazıldı (`disc` kontrolü `46.3 us/pol`, `alpha` `536.9 us`); `60,600` kontrolde **`0` hata** ile asalların yalnızca **`%1.97`**'sinin ramifiye olduğu görüldü. Ramifiye olmayan `%98` asal tamamen GPU'da paralel çözülürken, `%1.97` ramifiye asallar tam kesinlik için CPU Hanrot rutinine bırakıldı (`gpu_ropt_murphy.cu`).

### Parite, Ablasyon ve 60 Saniyelik Yarışma Sonuçları

| Deney (`c210`, `-t 8`, `true_best_0_8.polys` / `all52_ranked`) | CPU `polyselect_ropt` | Tam GPU `gpu-ropt` | Hızlanma / Sonuç |
| :--- | :--- | :--- | :--- |
| `GPU_ROPT_VERIFY=1` 1D Kök Eleme (`64` blok) | Referans (`2.180e-09`) | `score_mismatch = 0` | Bit-birebir eşit |
| `GPU_ROPT_VERIFY=1` Toplu `MurphyE` (`57.366` değerlendirme) | Referans | `mismatch = 0` | `max_rel_err = 1.873e-12` |
| 8-Polinom Ablasyonu (`-ropteffort 1`) | Duvar `118.31 s` (`stage2: 112.49 s`) | Duvar `63.64 s` (`stage2: 7.51 s`) | **`1.86×` duvar**, **`14.98×` Stage-2** |
| 8-Polinom Ablasyonu (`-ropteffort 3`) | Duvar `180.29 s` (`stage2: 133.24 s`) | Duvar `93.37 s` (`stage2: 8.15 s`) | **`1.93×` duvar**, **`16.35×` Stage-2** |
| Eşit 60 s Duvar Saati Yarışı (`all52`, `-ropteffort 1`) | **`0`** tamamlanan polinom | **`6`** polinom (`E'=3.425e-09`) | OpenMP 8-thread blokajını aştı |

`gpu-ropt` sonrasında Stage-2 payı toplam işin **`<%2`**'sine inmiş, kalan süre Stage-1 (`%45.4`) ve Tuning CPU (`%48.0`) tarafına kaymıştır (BULGU-07).

---

## 5. Faz 3: `glas-gpu-opt` (Opt 3A/3B), `GLAS_FILL_*` Platosu ve Slot-Sabitli `1/chunk` Yasası

### 5.1. Çekirdek Tasarımı (`src/glas_opt/sieve_core_gpu_opt.cu`)

Kafes elemesinin GPU tarafındaki üç ana sıcak noktasından ikisi (`resieve_small` ve `filter` primality) yeniden tasarlanmıştır:

- **Opt 3A (`resieve_small_kernel`):** Paylaşımlı bellek satır ofseti (`sj[k] = x >> t.logI`), katlanmış taban adresi (`base = (nr * t.j0 + pad) mod q`) ve tek asallar ($q \ge 3$, `vmax <= 0xFFFFFFFFULL`) için bölme/mod yerine tam 32-bit çarpımsal ters testi (`v * qinv <= (uint32_t)(M >> 32)`) uygulanarak `resieve_s` süresi **`1.50×–2.53×`** kısaltılmıştır.
- **Opt 3B (`filter_kernel` + ayrıştırılmış `filter_prime_{64,96,128}_kernel`):** Bileşikliği elenen adayların Miller-Rabin/primality testi için PCIe üzerinden CPU pinned belleğe gidip gelen kuyruk yapısı VRAM içine alınmıştır. Adaylar bit uzunluklarına göre 3 kompakt VRAM kuyruğuna (`d_mr64`: $< 2^{63}$, `d_mr96`: $[2^{63}, 2^{96})$, `d_mr128`: $\ge 2^{96}$, ~`3 MB/slot`) sıkıştırılmış ve `blockDim=128` sıfır-sapmalı ayrıştırılmış çekirdeklerle çalıştırılarak yalnız reddedilen adaylar için idempotent `meta[idx] = FMETA_REJECT` PCIe yazımı yapılmıştır (`filter_s` **`1.5×–2.4×`** hızlandı).

### 5.2. Deterministik Parite ve 4-Yönlü × 2-Tekrar Hızlanma Ölçümleri

`GLAS_COFAC_ADAPT=0 -ncurves0 0 -ncurves1 0` altında `c195_low` (`80` ilişki) ve `c210_rw16_low` (`219` ilişki) için **`sym_diff = 0`, `cof_diff = (0, 0)`, `overflow = 0`** kanıtlanmıştır. `reports/glas_opt3_bench.json` (`49q`, 2-tekrar termal dengeli ortalama) sonuçları aşağıdadır:

| Rejim & VRAM Düzeni | `stock_hmr0` (ab/s) | `stock_hmr1` (ab/s) | `opt_hmr0` (ab/s) | `opt_hmr1` (ab/s) | Kazanan & Çekirdek Kazancı |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `c195_6slot` (`A=29`, `6 slot × 0.80 GB`) | `67.75` | `73.17` (`+7.99%`) | `71.36` (`+5.33%`) | **`75.28` (`+%11.11`)** | `opt_hmr1`: `rs 1.635->1.060s`, `flt 3.060->0.995s` |
| `c210_rw16` (`1 slot × 4.80 GB`, CPU doygun) | `111.16` (`234.54d`) | `114.34` (`+2.86%`) | **`119.84` (`+%7.81`, `217.55d`)** | `119.64` (`+7.62%`) | `opt_hmr0`: `rs 2.985->1.180s (2.53×)`, `flt 3.010->1.555s` |
| `c210_lpb33_34` (`1 slot × 4.80 GB`, hafif CPU) | `64.07` (`209.50d`) | `67.56` (`+5.44%`) | `67.42` (`+5.23%`) | **`69.12` (`+%7.88`, `194.19d`)** | `opt_hmr1`: `rs 1.015->0.425s (2.39×)`, `flt 2.090->0.880s` |

**`HOST_MR=1` Çaprazlaması (BULGU-11):** CPU `facul` thread'lerinin zaten doygun olduğu `c210_rw16` rejiminde (`~84 s`), `HOST_MR=1` CPU'ya ek iş yükleyip `proc_thr`'yi `106.35 s`'ye şişirdiğinden GPU'da kalan `opt_hmr0` en hızlı seçenek olmuştur. CPU boşluğu bulunan `c195` ve `c210_lpb33_34`'te ise `opt_hmr1` öndedir.

### 5.3. `sm_120` Donanım Sınırı ve `GLAS_FILL_*` Platosu

`reports/sonnet_3checks_report.json` kapsamında `region_kernel`'in (`76.528 KB` SMEM, `1024 threads/block`) yalnızca **`%66.7` (1 blok/SM)** dolulukta kalmasının tüketici `sm_120` mimarisindeki `100 KB/SM` fiziksel SMEM sınırından kaynaklandığı doğrulanmıştır; H100/B200'de (`228 KB/SM`, `2048 thr/SM`) aynı çekirdek kaynak kod değişmeden doğal **2 blok/SM** çalışmaktadır (BULGU-09). Ayrıca 15 yerleşik `GLAS_FILL_*` ve `GLAS_BUCKET_SLAB` ayar düğmesi üzerinde yapılan taramada (`c195_6slot` ve `c210_lpb33_34` 49q × 2-tekrar) `rw16` (`79.77`) üzerine `>= %2` net kazanç çıkmamış (`rw8_lean_b6 = 81.19`, `+%1.77`), stok fill düğmelerinin platoda olduğu kanıtlanmıştır.

### 5.4. Slot-Sabitli (`GLAS_GPU_SLOTS=1`) 4-Nokta Chunk Eğimi Yasası

Chunk boyutu küçültülürken otomatik slot sayısı artışını izole etmek için **`GLAS_GPU_SLOTS=1`** sabitlenerek `c210_lpb33_34 low (17q)` üzerinde 4 chunk noktası ölçülmüştür (`reports/final_capstone_c230_report.json`):

| Chunk Boyutu | Sweep / özel-$q$ | `fill_s` (s) | `region_s` (s) | `steady_s` (s) | Hız (`ab/s`) | Kayıt Tipi |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `2^28` | `8` | `1.95` | `1.89` | `4.72` | `81.78` | Ölçüm (`GLAS_GPU_SLOTS=1`) |
| `2^26` | `32` | `3.26` | `2.13` | `6.34` | `60.88` | Ölçüm (`GLAS_GPU_SLOTS=1`) |
| `2^24` | `128` | `7.24` | `1.98` | `10.96` | `35.22` | Ölçüm (`GLAS_GPU_SLOTS=1`) |
| `2^22` | `512` | `19.04` | `1.98` | `25.52` | `15.13` | Ölçüm (`GLAS_GPU_SLOTS=1`) |
| `2^31` (H100/B200) | `1` | **`2.265`** (OLS) | `~1.98` | — | — | **OLS (`R^2 = 0.994972`)** |

En küçük kareler (OLS) regresyonu **`fill_s = 2.2321 + 0.03318 × sweeps`** (**$R^2 = 0.994972$**) vermiş, `region_s` ise tüm aralıkta `~1.98 s` sabit kalmıştır. Buna göre 8 GB VRAM kısıtı yüzünden `2^24` (128 sweep) ile çalışmak zorunda kalan büyük basamaklarda (`c230` ve `c270`) 80 GB+ GPU'da tek sweep (`2^31`) moduna geçilmesi, yalnız **`fill` süresini `2.265 / 6.479 = 0.3496×` (`-%65.0`)** azaltan yapısal $O(n_{\text{fb}} \cdot \text{alan} / \text{chunk})$ mekanizmasını doğrulamaktadır (BULGU-10).

---

## 6. RSA-768 (`c230`) Uçtan Uca Doğrulama

8-adaylı ham stok `c230.poly` (`E' = 1.2049e-11`) yerine, RTX 5060 üzerinde `gps1` (`-d 6 -P 5000000 -admax 10860 -sopt-gpu 1`, `258.81 s`, `251` aday) + `gpu-ropt e1` (`143.27 s`, top 16) + `e2` (`64.80 s`, top 4) ile **`reports/c230_best.poly`** üretilmiştir: **`E' = 2.1530e-11` (`+%78.68`)**, `algebraic_alpha = -10.499` (vs `-7.305`). `makefb` (`lim1 = 1,644,872,548`, `1381.2 MB`) `97.47 s` sürmüştür.

Tüm `45q` (`low + mid + high`, `1 slot, chunk 2^24, 3.68 GB/slot`, `0 overflow`) uçtan uca sonuçları aşağıdadır:

| Polinom & Rejim | Motor & Konfigürasyon | Doğrulanan İlişki | Steady (s) | Hız (`ab/s`) | Çekirdek (`Opt 3` Kazancı) | Proj. Maliyet (`GPU-Gün`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Ham `c230.poly` (`lpb=34/35`) | `stock_hmr0` | `104` (`46q`) | `58.06` | `1.791` | Taban | `14,556.8` |
| Ham `c230.poly` (`lpb=34/35`) | `opt_hmr0` | `104` (`46q`) | — | `1.892` | `+%5.6` | — |
| Ham `c230.poly` (`lpb=34/35`) | `opt_hmr1` | `104` (`46q`) | — | `2.077` | `+%16.0` | `12,552.3` |
| `c230_best.poly` (`lpb=34/35`) | `stock_hmr0` | `218` (birebir) | `55.84` | `3.904` | Taban (yeni pol) | `6,678.0` (`-%54.1`) |
| `c230_best.poly` (`lpb=34/35`) | `opt_hmr0` | `218` (birebir) | `53.22` | `4.096` | `+%4.9` | `6,364.7` |
| **`c230_best.poly` (`lpb=34/35`)** | **`opt_hmr1`** | **`218` (birebir)** | **`48.72`** | **`4.475`** | **`+%14.6` (`2.50×` toplam)** | **`5,826.5` (`-%60.0`)** |
| `c230_best.poly` (`lpb=35/36`) | `stock_hmr0` | `428` (birebir) | — | `7.464` | Taban | `6,777.4` |
| `c230_best.poly` (`lpb=35/36`) | `opt_hmr1` | `428` (birebir) | — | `8.629` | `+%15.6` | `5,862.6` |

---

## 7. Faz 4: NVIDIA H100 SXM5 (80 GB HBM3, `sm_90`) Canlı Bulut Doğrulaması

Faz 0–3'te geliştirilen bütün kaynak yığını (`cado-nfs-gpu` `b5ca9c4`, `glas-gpu`, `glas-gpu-opt`, `gpu-ropt`, `gps1`), Lambda Cloud üzerinde tekil bir **NVIDIA H100 80GB HBM3 SXM5 (`132 SM`, `26 vCPU`, `221.2 GiB` sistem RAM)** düğümünde `-arch=sm_90` ile derlenip canlı test edilmiştir (`reports/phase4_h100_report.json`, `reports/h100_gpu_stage_stats.txt`).

### 7.1. H100 Donanım Karakterizasyonu ve `sm_90` Deterministik Parite

Yerel `libcudart.so` (`cudaDeviceGetAttribute`) sorgusu RTX 5060 `sm_120` tespitimizi birebir doğrulamıştır: H100 SXM5 `132 SM`, `2,048 threads/SM`, **`233,472 B` (~228 KB) SMEM/SM**, `50 MiB L2`, `5120-bit` HBM3 ve `79.18 GiB` VRAM sunmaktadır (`region_kernel`'in `76,528 B` SMEM ihtiyacı SMEM bazında `3` blok/SM'ye sığmaktadır; `1,024` thread nedeniyle aktif sınır `2 blok/SM` = `%100` thread doluluğudur). `c210_best_3x` (`GLAS_COFAC_ADAPT=0 -ncurves0 0 -ncurves1 0`) deterministik parite testinde `stock = 89`, `opt = 89`, **`sym_diff = 0`, `overflow = 0`** alınmıştır.

### 7.2. `gpu-ropt` H100 Parite ve Ablasyonu (`true_best_0_8.polys`, `-t 16`)

| Deney (`c210`, `-t 16`, H100 SXM5) | CPU `polyselect_ropt` | Tam GPU `gpu-ropt` | Doğrulama & Hızlanma |
| :--- | :--- | :--- | :--- |
| `GPU_ROPT_VERIFY=1` (`e1` tam parite) | Referans (`2.184e-09`) | `score_mismatch=0` (`64` blok), `mismatch=0` (`231.561` `MurphyE`) | `max_rel_err = 5.258e-12` |
| 8-Polinom (`-ropteffort 1`, `VERIFY=1` açık) | `109.86 s` | `67.20 s` | **`1.64×`** duvar hızlanması |
| **8-Polinom (`-ropteffort 3`)** | **`159.36 s`** | **`73.15 s`** | **`2.18×`** duvar hızlanması (`MurphyE=2.214e-09`) |

### 7.3. H100 `GLAS_GPU_SLOTS=1` Chunk Eğimi (`2^24 → 2^31`, `c210_best_3x`)

RTX 5060'ta yalnız `2^22..2^28` aralığı ölçülebilen `GLAS_GPU_SLOTS=1` eğimi H100'de gerçek **`2^30` ve `2^31` (1 sweep/sq)** noktalarına kadar canlı ölçülmüştür (`0 overflow`):

| Chunk (`GLAS_GPU_SLOTS=1`) | Slot Boyutu | `18q` Steady / Hız (`phase4_h100_report.json`) | `22q` Aşama Dökümü (`h100_gpu_stage_stats.txt`) | Gözlem |
| :--- | :--- | :--- | :--- | :--- |
| `2^24` (`128` sweep) | `1.42 GB` | `4.36 s` (`108.95 ab/s`) | `fill 1.88s · reg 0.48s · rs 0.87s · flt 1.50s` | Küçük chunk yükü baskın |
| `2^26` (`32` sweep) | `2.11 GB` | `3.04 s` (`156.25 ab/s`) | — | Hızlı iyileşme |
| **`2^28` (`8` sweep)** | **`4.87 GB`** | `2.68 s` (`177.24 ab/s`) | **`steady 2.85s · fill 0.84s · reg 0.29s · flt 0.40s`** | **En düşük GPU çekirdek + başlatma maliyeti** |
| **`2^30` (`2` sweep)** | **`15.91 GB`** | **`2.66 s` (`178.95 ab/s`)** | `steady 2.96s · fill 0.85s · reg 0.26s · flt 0.23s` | **En yüksek `18q` steady hızı** |
| `2^31` (`1` sweep) | `30.64 GB` | `2.85 s` (`167.02 ab/s`) | `steady 3.08s · fill 0.90s · flt 0.03s · pinned 0.85s` | `pinned` (`0.85s`) + `%7.01` GPU holes nedeniyle geri düştü |

### 7.4. Çok-Basamaklı H100 Karşılaştırması (`c210`, `RSA-768`, Resmi `RSA-240` ve `RSA-250`)

| Basamak & Rejim | Slot / Chunk | `stock_hmr0` (`ab/s`) | `stock_hmr1` (`ab/s`) | `opt_hmr0` (`ab/s`) | `opt_hmr1` (`ab/s`) | H100 vs 5060 / Öne Çıkan Bulgu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `c210_best_3x` (`lpb=33/34`, `45q`, 2-rep) | Oto-slot | `156.99` (`85.50d`) | `158.42` (`+0.91%`) | `159.85` (`+1.82%`) | **`165.23` (`+%5.25`, `81.24d`)** | `Opt 3 + hmr1` `+%5.25`, **`2.39×`** vs RTX 5060 (`69.12`) |
| `c230_best` (**RSA-768**, `45q`, 2-rep) | `8 × 2^28` (`7.40 GB`) | **`49.96` (`521.8d`)** | `48.07` (`-3.79%`) | `49.31` (`-1.30%`) | `48.81` (`-2.30%`) | RTX 5060 (`4.475`) → H100 **`11.2×`**; `8-slot` CPU/stream doygun |
| Resmi **`RSA-240`** (`795-bit`, `10q`) | `6 × 2^28` (`9.07 GB`) | `31.49` | `31.73` (`+0.77%`) | **`32.35` (`+%2.72`)** | `32.17` (`+2.16%`) | `opt_hmr0` lider (`0 overflow`) |
| Resmi **`RSA-250`** (`829-bit`, `11q`) | `6 × 2^28` (`9.27 GB`) | `20.86` | **`24.64` (`+%18.12`)** | `20.01` (`-4.07%`) | **`24.44` (`+%17.19`)** | `HOST_MR=1` (`low 3q` duvar `18.16s -> 10.59s`, `filter 3.0×`) |

### 7.5. Çapraz-Mimari Taşınabilirlik Analizi: `Opt 3` Çoklu-Slot H100'de Neden Farklı Davrandı?

H100 ölçümleri, tüketici GPU'dan veri merkezi GPU'ya geçişte kritik bir mimari dersi ortaya çıkardı:
- `c210` (`+%5.25`) ve `RSA-240` (`+%2.72`) üzerinde `glas-gpu-opt` pozitif hızlanma sağlarken, **8 eşzamanlı slot** çalıştıran `c230` (`4.10 s` toplam steady, `0.84 s` GPU span) ve `RSA-250`'de `opt_hmr0` stok ikilinin hafifçe gerisinde kaldı (`-1.3%` ve `-4.07%`).
- Ham `h100_gpu_stage_stats.txt` (`low 3q` / `low 15q`) verisi nedenini açıklıyor: H100'de `8` eşzamanlı CUDA akışında `fill` (`1.55–1.73 s`) + `region` (`0.55 s`) çalışırken küçük `resieve` ve `filter` işleri büyük ölçüde gizleniyor; buna karşılık Opt 3B'deki ek `d_mr_cnt` sayacı kopyalaması/çekirdek başlatma gecikmesi çoklu akışta ek ek yük oluşturuyor. Öte yandan **`RSA-250`** üzerinde `GLAS_FLT_HOST_MR=1` (`stock_hmr1` ve `opt_hmr1`), cihaz `filter` süresini `0.72 s -> 0.23–0.24 s`'ye (**`3.0×`**) indirerek hem `startup` hem `steady` toplam duvar süresinde **`+%17.2–+%18.1`** kazanç sağladı (`opt_hmr1`: `10.59 s` duvar vs `stock_hmr0`: `18.16 s`).

---

## 8. Amdahl Ağırlıklı H100/B200 Taşınabilirlik ve Rekabet Analizi

Bu projedeki kazançların H100/B200 üzerinde **halihazırda olgunlaşmış bir CADO-NFS + `glas-gpu` hattına** kıyasla uçtan uca ne kadar hızlanma vereceği hesaplanırken iki hata kaynağı bilinçli olarak dışlanmıştır: (a) `c230`'daki `-%60.0` kazancının büyük bölümü ham 8-adaylı taban polinomun düzeltilmesinden geldiği için olgun rakibe karşı bu sayı kullanılamaz; (b) `gpu-ropt`'un duvar hızlanması (`RTX 5060: 1.86×–1.93×`, **`H100: 1.64×–2.18×`**) hem polinom süresini kısaltmak hem de ekstra $E'$ almak olarak **çifte sayılamaz**.

RSA-240 literatür referans faz dağılımı (Boudot et al., 2020: eleme $\approx \%80$, polinom seçimi $\approx \%8$, lineer cebir $\approx \%12$) esas alınarak toplam yeni süre şu açık formülle hesaplanır:

$$T_{\text{yeni}} = \frac{w_{\text{poly}}}{S_{\text{poly}}} + \frac{w_{\text{sieve}}}{s_{\text{opt3}} \cdot s_{E} \cdot s_{\text{reg}}} + \frac{w_{\text{la}}}{S_{\text{la}}}, \qquad \text{Hızlanma} = \frac{1}{T_{\text{yeni}}}$$

Burada $w_{\text{poly}} = 0.08$, $w_{\text{sieve}} = 0.80$, $w_{\text{la}} = 0.12$ ve lineer cebir henüz değiştirilmediği için $S_{\text{la}} = 1.00$ alınmıştır. Çifte sayım yasağı uyarınca `gpu-ropt` ya $T_{\text{poly}} = 0.08$ bütçesini sabit tutup ~2× fazla aday tarayarak ek $s_E \in [1.01, 1.04]$ üretir, ya da $s_E = 1.00$ bırakılarak yalnızca `ropt` süresi kısaltılır ($T_{\text{poly}} = 0.08 \cdot (0.5 + 0.5 / 1.89) = 0.0612$). H100 üzerinde doğrudan ölçülen eleme oranları (`c210 +%5.25`, `rsa240 +%2.72`) özellikle Muhafazakâr (`-%4.6 / 1.048×`) ve alt-Orta bandın fiziksel olarak doğrulandığını göstermektedir:

| Senaryo | Ağırlıklar (`P / E / LA`) | $s_{\text{opt3}}$ | $s_E$ | $s_{\text{reg}}$ | $T_{\text{poly}}$ | $S_{\text{sieve}}$ | $T_{\text{yeni}}$ | Maliyet Farkı | Toplam Hız |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Muhafazakâr** | `0.08 / 0.80 / 0.12` | `1.05` | `1.01` | `1.00` | `0.0800` | `1.0605` | `0.9544` | **`-%4.6`** | **`1.048×`** |
| **Beklenen (Orta)** | `0.08 / 0.80 / 0.12` | `1.11` | `1.02` | `1.00` | `0.0800` | `1.1322` | `0.9066` | **`-%9.3`** | **`1.103×`** |
| **İyimser** | `0.08 / 0.80 / 0.12` | `1.12` | `1.04` | `1.05` | `0.0800` | `1.2230` | `0.8541` | **`-%14.6`** | **`1.171×`** |
| *Duyarlılık: Süre Kısaltma* | `0.08 / 0.80 / 0.12` | `1.11` | `1.00` | `1.00` | `0.0612` | `1.1100` | `0.9019` | **`-%9.8`** | **`1.109×`** |
| *Duyarlılık: Büyük Eleme Payı* | `0.05 / 0.85 / 0.10` | `1.11` | `1.02` | `1.00` | `0.0500` | `1.1322` | `0.9008` | **`-%9.9`** | **`1.110×`** |

**Objektif Rekabet Konumlandırması:** Bu çalışma bizi tek başına "dünyanın en hızlısı" yapmaz; ancak stok açık-kaynak CADO-NFS + `glas-gpu` hattına kıyasla H100 üzerinde doğrudan doğrulanmış **`gpu-ropt` (`1.64×–2.18×`)** ve orta/alt-ölçek elemede (**`c210 +%5.25`**, **`RSA-240 +%2.72`**) kanıtlanmış gerçek kazanımlar sunar; yüksek slot sayısında (`8 slot`) `Opt 3` kazancının azalması ise sonraki `fill_kernel` + `bwc` odaklı çalışma için net yön gösterir.

---

## 9. Geçerlilik Tehditleri, Sınırlamalar ve Gelecek Çalışma

1. **Çoklu-Slot H100'de `Opt 3B` Ölçeklenme Davranışı:** Tek veya az slotlu rejimlerde (`c195`, `c210`, `RSA-240`) pozitif kazanç veren `Opt 3`, `c230` (8 slot) ve `RSA-250` üzerinde nötr/hafif eksi kalmıştır; HBM3e altında cihaz-içi dinamik kuyruk veya sıfır-kopyalı birleştirme (*kernel fusion*) gerektirir.
2. **Donanım Profilcisi (`ncu`) Yokluğu:** Laptop tarafında VBS+WSL2 BSOD riski nedeniyle `ncu` çalıştırılmamış, kiralanan H100 Lambda Stack imajında da `ncu` ikilisi kurulu olmadığı için (`no_ncu_binary`) çekirdek seviyesi sayaçlar yerine duvar süresi ve `GLAS_GPU_STATS=1` aşama zamanları kullanılmıştır.
3. **Lineer Cebir Payı (%12) ve `fill_kernel` Gövdesi:** `bwc` (CUDA SpMV), `lingen` ve `fill_kernel`'in kendi bellek/bucket algoritması henüz değiştirilmemiştir; gelecek aşamada `+%25–%100` bandındaki büyük sıçrama potansiyeli doğrudan `fill_kernel` yeniden tasarımı + `GPU-ECM` + `bwc CUDA` hattındadır.
4. **RSA-896 (`c270`) Aşaması:** Resmi `RSA-240` ve `RSA-250` basamakları H100'de `0 overflow` ile doğrulanmıştır; gerçek bir RSA-896 (`c270`) kırılımı için olgun degree-6 polinom seçimi (`gpu-ropt Stage-1 GPU` uzantısıyla) ve çoklu-GPU küme planlaması sonraki adım olarak kalmaktadır.

---

## 10. Tekrarlanabilirlik, Yapıt Envanteri ve Sürüm Günlüğü

Tüm ham veriler, kaynak kodlar, Faz 4 H100 betikleri ve çalışma raporları masaüstü `C:\Users\hakan\OneDrive\Desktop\GNFS-GPU-Lab\` klasöründe tutulmaktadır:

- **CUDA Çekirdekleri:** `src/glas_opt/sieve_core_gpu_opt.cu` (`glas-gpu-opt`), `src/gpu_ropt/gpu_ropt_sieve.cu`, `src/gpu_ropt/gpu_ropt_murphy.cu`, `src/gpu_ropt/ropt_stage2_gpu.cpp`
- **Faz 4 Bulut Paketi & Logları:** `phase4_h100/phase4_h100_bundle.tar.gz`, `phase4_h100/bundle/{setup_and_build_h100.sh, run_phase4_h100_suite.py}`, `phase4_h100/{build_h100.log, suite_h100.log, finalize_h100.log}`
- **Doğrulanmış Ham Raporlar:** `reports/phase4_h100_report.json`, `reports/h100_gpu_stage_stats.txt`, `reports/final_capstone_c230_report.json`, `reports/c230_best.poly`, `reports/glas_opt3_bench.json`, `reports/sonnet_3checks_report.json`, `reports/exp3_validation_and_roofline.json`, `reports/gpu_ropt_bench.json`, `reports/ropt_phase1_report.json`, `reports/gpu_regime_bench_results.csv`, `reports/native_vram_ladder.csv`
- **Referanslar:** F. Boudot et al., *Comparing the difficulty of factorization and discrete logarithm: a 240-digit experiment* (CRYPTO 2020) & RSA-250 duyurusu (2020); CADO-NFS & `glas-gpu` CUDA Lattice Siever; B. Murphy, *Polynomial Selection for the Number Field Sieve* (1999); S. Bai, R. P. Brent, E. Thomé, *Root optimization of polynomials in the number field sieve* (Math. Comp. 2016).

### Sürüm Geçmişi (Canlı Güncelleme Günlüğü)

- **v0.3 (2026-12-07):** Faz 0–3 tamamlandı (`RTX 5060 sm_120`); `glas-gpu-opt` Opt 3A/3B, `sm_120` sınırları, 15 `GLAS_FILL_*` taraması, `GLAS_GPU_SLOTS=1` chunk eğimi (`R^2=0.995`), `c230` RSA-768 (`-%60.0`) ve açık Amdahl duyarlılık tablosu eklendi.
- **v1.0 (2026-12-07 — Faz 4 H100 Tamamlandı):** Lambda Cloud `NVIDIA H100 80GB HBM3 SXM5 (sm_90, 132 SM, 228 KB/SM)` üzerinde canlı doğrulama tamamlandı: `sm_90` parite (`89=89`, `sym_diff=0`), `gpu-ropt e3` `2.18×` (`231.561` `MurphyE` parity), `c210_best_3x` `+%5.25` (`165.23 ab/s`), `RSA-768` `49.96 ab/s` (`521.8 H100-gün`, `11.2×` vs RTX 5060), resmi `RSA-240` `32.35 ab/s` (`+%2.72`), resmi `RSA-250` `24.64 ab/s` (`+%18.12 HOST_MR`), `chunk 2^24..2^31` tatlÄ± nokta (`2^28–2^30`) bulgusu ve dürüst çoklu-slot taşınabilirlik analizi eklendi.

---

## 11. Faz 5: 4-Mimari Evrensel Derleme, Tek-GPU `bwc-gpu` Düzeltmesi ve Canlı FactorDB Kırılımları (`c115` – `c150 FF`)

- **Evrensel Fatbinary (`sm_80 / sm_89 / sm_90 / sm_120` + `x86-64-v3`):** `sieve_core_gpu.cu` ve `sieve_core_gpu_opt.cu` içindeki cluster çağrılarını `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` koruması altına alarak Ada (`L4 sm_89`) ve Ampere (`A100 sm_80`) dahil tüm hedef mimarileri tek yeniden konumlandırılabilir arşivde topladık.
- **`GLAS_SKIP_BOUND=2` Parite Kazancı:** Kontrollü `c130` (`q=750k..760k`, `I=13`) taramalarında `SB=2`, hem `L4` (`33,751.7 rel/s`, `21.43×` CPU `las`) hem `A100` (`56,742.0 rel/s`, `+20.0%` net `rel/s`, `1.68×` L4, `36.0×` 12-thr CPU `las`) üzerinde aynı `+%22.35` net ilişki artışını sağladı.
- **Tek-GPU `spmv_gf2.cu:1016` Combine Bug Düzeltmesi:** `SPMV_GF2_NGPU=1` (`mpi=1x1`) altında `spmv_gf2_gather` fonksiyonunun `in_place=true` ile `p.nrep = 0` bırakması yüzünden `gmksol` içindeki `arena_dev_addmul64` (`if (!p.nrep || p.rep_wgen != p.wgen)`) çöküyordu (`rc=134`). `if (p.nrep && p.rep_wgen != p.wgen)` düzeltmesiyle `c60` (`bwc_real=1.79 s`), `c133` `gkrylov` (`77.49 s` vs `~23 min` CPU, `~18×`) ve `c150` `gmksol` (`0.005 s/iter`) sorunsuz çalıştı (`glingen` tek GPU `L=94,208`'de spin-loop'a girdiği için `lingen_b64 thr=3x4` varsayılan yapıldı ve `318.9 s`'de tamamlandı).
- **Uçtan Uca Canlı FactorDB Keşifleri (`FF`):**
  - `Conway Climb 777` term 77 (`c115`, L4 `sm_89`): `1,189.81 s` (`p47 × p68`, FactorDB `1100000004709961524 -> FF`).
  - `331#/5 - 1` (`c133`, A100-40GB `sm_80`): `5,335.4 s` (`p35 × p99`, FactorDB `1100000000001535440 -> FF`; `55.23M` rel `~8m32s`).
  - **`(401# + 25) / 156470925075445` (`c150`, A100-80GB `sm_80`):** **`~3 sa 58 dk`** net aktif hesaplama ile `p30 × p46 × p75` asallarına ayrıldı (FactorDB `1100000000004419006` ve ebeveyn `401# + 25` `1000000000011262049 -> FF`; `163.4M` rel `~99m`, `2.99M`-satır matris `bwc` toplam `~17.9m`).

- **v2.0 (2026-12-14 — Faz 5 Tamamlandı):** `sm_89` (`L4`) + `sm_80` (`A100-40GB/80GB`) doğrulaması, tek-GPU `spmv_gf2.cu` düzeltmesi (`patches/spmv_gf2_single_gpu_combine.patch`) ve `Conway 777 (c115)` + `331#/5 - 1 (c133)` + `(401# + 25)/156470925075445 (c150)` canlı FactorDB `FF` kırılımları eklendi.
