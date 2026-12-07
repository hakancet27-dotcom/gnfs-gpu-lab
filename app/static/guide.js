/* Detailed Turkish workflow guide, enriched 33-term glossary,
   9-step high-school-level GNFS math models, and interactive math helpers. */

export const WORKFLOW_STEPS = [
  {
    step: 1,
    view: "ladder",
    title: "Merdiven & VRAM: Kartın gerçek sınırını gör",
    what: "Bu ekran RTX 5060 (8 GB) ekran kartının kaç haneli RSA sayılarına kadar sorunsuz çalışabildiğini, nerede CPU'dan daha hızlı olduğunu ve tam olarak hangi noktada bellek duvarına çarptığını kanıtlar.",
    lookAt: "Üstteki grafik iki katlıdır: Üst kat saniyede üretilen ilişki hızını (ab/s — log ölçek, yukarıdaki nokta daha hızlı), alt kat ise kartın kullandığı gerçek VRAM belleğini (GiB) gösterir. Kırmızı kesik çizgi kartın 7.96 GiB (8151 MiB) fiziksel sınırıdır.",
    action: "Tablodan c190, c195, c230 ve c240 satırlarına sırayla tıklayıp sağdaki 'Basamak Denetçisi'nde açılan sade Türkçe özeti ve altındaki GLAS Stats / Log sekmelerini okuyun.",
    expect: "c150–c190 arası GPU'nun CPU'yu 1.3×–13.3× geçtiğini; c195'in parametre (lambda) hatası dersi verdiğini; c230 (RSA-768)'un 0.84 GiB payla geçtiğini; c240 (RSA-240)'ın ise 5.00 GiB > 3.21 GiB ile fiziksel sınırda durduğunu görürsünüz.",
    watchOut: "c195 kırmızı görünse de bir donanım hatası değildir; params.c195 dosyasında lambda0 eksik olduğu için glas.cpp'nin otomatik +0.3 eklemesinden doğan taşmadır.",
  },
  {
    step: 2,
    view: "poly",
    title: "Polinom & Murphy-E: İyi aday polinom seç ve ölç",
    what: "Büyük bir RSA sayısını (N) çarpanlarına ayırmadan önce onu küçük parçalara bölen iki polinom (f ve g) seçilir. Kötü polinomla eleme aylarca sürebilirken iyi polinomla aynı iş çok daha hızlı biter.",
    lookAt: "Solda diskteki hazır .poly dosyalarının listesi, altında ise seçilen dosyanın katsayıları (Y0, Y1, c0..c6, skew) yer alır. Sağ üstte CADO-NFS'in gerçek 'alpha' programını çağıran Murphy-E hesaplayıcı vardır.",
    action: "Soldan rsa240.poly satırına tıklayın, 'Murphy-E Formuna Aktar' (veya listeden rsa240.poly seçili kalsın) deyip 'Murphy-E hesapla' düğmesine basın. İsterseniz alttaki Polyselect formuyla yeni bir test sayısı için sıfırdan polinom üretebilirsiniz.",
    expect: "rsa240.poly için hesaplanan Murphy-E (7.409797e-13), dünya rekoru referans değeriyle (7.41e-13) %0.0 farkla eşleşir; alpha(poly1) = -8.48 çıkar.",
    watchOut: "Polyselect çalıştırırken P Limiti'ni test amaçlı 100.000 civarında tutun. 10.000.000 gibi dev değerler tek polinom için 15 dakika harcayabilir.",
  },
  {
    step: 3,
    view: "sampling",
    title: "Q-Sampling: Tam iş yerine 3 küçük kesit dene",
    what: "200+ basamaklı bir sayının tüm elemesini bitirmek günler sürer. Q-Sampling, aralığın başından (low), ortasından (mid) ve sonundan (high) sadece birkaç dilim (örneğin 5'er special-q) alıp gerçek eleme hızını saniyeler içinde ölçer.",
    lookAt: "Sol tarafta seçtiğiniz polinom, CADO parametre seti (lim, lpb, mfb) ve otomatik hesaplanan lambda0/lambda1 koruma bandı bulunur. Sağ tarafta çalışan GPU/CPU görevinin canlı log akışı ve acil 'Görevi durdur' düğmesi yer alır.",
    action: "Polinom olarak c195.poly, parametre olarak c195, motor olarak glas-gpu ve blok başına q = 3 veya 5 seçip 'Q-Sampling başlat' düğmesine basın.",
    expect: "~10–15 saniye içinde low/mid/high blokları tamamlanır ve ağırlıklı ab/s hızı yazılır. Eğer 'Her İkisi (GPU + CPU)' seçilirse iki motor aynı özel-q'lar üzerinde birebir kıyaslanır.",
    watchOut: "c200 ve üzeri parametrelerde (lim > 150M veya I >= 16) CPU 'las' motoru 11.8 GB WSL RAM'ine sığmayıp OOM yer; yüksek basamaklarda sadece glas-gpu seçin.",
  },
  {
    step: 4,
    view: "params",
    title: "Bulut GPU: Hangi basamak hangi karta sığar?",
    what: "CADO-NFS'in c150'den c344'e kadar 23 standart parametre setini yerel RTX 5060 (8 GB) ve buluttan kiralanabilecek 24 GB / 48 GB / 80 GB GPU'larla karşılaştırarak donanım ve maliyet kararı almanızı sağlar.",
    lookAt: "Üst grafikte her çubuğun turuncu alt kısmı asal tablosunun (Factor Base) GPU'da kapladığı yeri, üst kısmı ise en küçük eleme yuvasının (1 slot) istediği belleği gösterir. Kesik çizgi seçtiğiniz GPU'nun kapasitesidir.",
    action: "Sağ üstteki 'Hedef GPU' menüsünden 8 GB, 24 GB, 48 GB ve 80 GB seçeneklerini sırayla değiştirin; alttaki tabloda yeşil tiklerin (✓) hangi basamağa kadar uzandığını inceleyin.",
    expect: "8 GB RTX 5060'ın c230 (RSA-768)'a kadar sığdığını; c240 (RSA-240) ve c250 için 24 GB sınıfı bir kartın rahat yettiğini; c311–c344 için ise 48–80 GB sınıfına çıkmak gerektiğini görürsünüz.",
    watchOut: "Tahmini değerler RTX 5060 üzerinde c195–c240 aralığında yaptığımız gerçek ölçümlerle kalibre edilmiştir; gerçek koşuda %80 CUDA bütçe kuralı nedeniyle kart toplamının tamamı slot'a verilmez.",
  },
  {
    step: 5,
    view: "math",
    title: "Matematik & Modeller: Formülleri ve simülatörleri dene",
    what: "Bu ekran GNFS'in iki kare farkından 32-bit qinv modüler hilesine ve 1/chunk VRAM ekstrapolasyonuna kadar tüm temel matematiğini lise düzeyinde adım adım açıklar.",
    lookAt: "Üstte 9 kartlık matematik akışı (İki Kare Farkı, Dickman ρ(u), Eşik/lambda, 1/chunk Yasası, Opt 3A qinv), altta ise canlı Dickman-ρ (Deney A) ve VRAM Duvarı (Deney B) simülatörleri bulunur.",
    action: "Sayı basamağı (x) ve pürüzsüzlük sınırı (B) sürgülerini oynatıp ρ(u) olasılığının nasıl katlandığını görün; ardından chunk ve SMEM modellerini inceleyin.",
    expect: "Polinom normunu veya büyük asal sınırını küçük bir miktar iyileştirmenin neden GPU-gün maliyetinde %44–%60 tasarruf sağladığını sezgisel olarak anlarsınız.",
    watchOut: "Simülatörler eğitim ve hızlı kestirim amaçlıdır; kesin üretim kararları için Q-Sampling (en az 45–49 special-q) doğrulaması esas alınır.",
  },
  {
    step: 6,
    view: "journal",
    title: "Çalışma Günlüğü & Makale: Faz 0–4 (RTX 5060 + H100 SXM5) Sonuçları",
    what: "Projede bugüne kadar ölçülen tüm bilimsel bulguları, gpu-ropt (Stage-2/MurphyE), glas-gpu-opt (Opt 3A/3B), 15 düğmeli GLAS_FILL platosunu, chunk eğimini, H100 SXM5 (c210, RSA-768, resmi RSA-240 ve RSA-250) doğrulamalarını, Amdahl modelini ve canlı bilimsel makaleyi (v1.0) tek yerde toplar.",
    lookAt: "En üstte 4 KPI kartı, altında RSA-896 yol haritası (%100 — 5/5 Faz tamamlandı), 14 gizli bulgu (BULGU-01..14), H100 & Amdahl tabloları ve 'Bilimsel Makale (Canlı Taslak)' alt sekmesi yer alır.",
    action: "Alt sekmeden 'Bilimsel Makale (Canlı Taslak)' görünümüne geçip Markdown'ı kopyalayabilir/indirebilir veya H100 vs RTX 5060 tablolarını karşılaştırabilirsiniz.",
    expect: "RTX 5060 üzerinde c230'un 14,556.8 → 5,826.5 GPU-gün (-%60.0), H100 SXM5'te ise 521.8 H100-gün (11.2×), gpu-ropt e3'ün 2.18× ve resmi RSA-250'de HOST_MR=1'in +%18.1 kazandırdığını görürsünüz.",
    watchOut: "Çalışma Günlüğü doğrudan masaüstü reports/ klasöründeki JSON/CSV ve PAPER_DRAFT.md dosyalarını okur; herhangi bir arka plan CUDA işi başlatmaz.",
  },
];

export const GLOSSARY = [
  {
    term: "GNFS",
    direction: "Temel Kavram",
    short: "General Number Field Sieve — çok büyük sayıları (150–250+ basamak) çarpanlarına ayırmak için bilinen en hızlı klasik yöntem.",
    analogy: "İki büyük asalın çarpımını (N = p × q) doğrudan bölmeye çalışmak evrenin yaşından uzun sürer. GNFS bunun yerine x² − y² ≡ 0 (mod N) kuran küçük çarpanlı ilişkiler toplar ve lineer cebirle çarpanları çıkarır.",
    example: "RSA-768 (232 basamak) ve RSA-240 (240 basamak) bu algoritmayla çözülmüştür.",
  },
  {
    term: "Basamak (c150–c240)",
    direction: "Yüksek = Daha zor problem",
    short: "Çarpanlarına ayrılmak istenen sayının ondalık basamak sayısı (c240 = 240 haneli sayı).",
    analogy: "Basamak her +10 arttığında yalnızca süre uzamaz; GPU belleğinde tutulması gereken asal sayılar listesi de büyüdüğü için kartın VRAM sınırı test edilmiş olur.",
    example: "8 GB RTX 5060 yerel olarak c230 (RSA-768) basamağını geçti, c240'ta bellek duvarına çarptı.",
  },
  {
    term: "Polinom (.poly)",
    direction: "Girdi Dosyası",
    short: "Büyük N sayısını eleme sırasında çok daha küçük değerler üreten iki polinom denklemine (f ve g) bağlayan dosya.",
    analogy: "Aynı dağı tırmanmak için dik uçurum yerine eğimi yumuşak patika seçmeye benzer. Polinom ne kadar iyiyse GPU o kadar küçük sayılarla uğraşır ve daha çok ilişki bulur.",
    example: "rsa240.poly 2019 rekorunda kullanılan yayınlanmış yüksek kaliteli polinomdur.",
  },
  {
    term: "Derece (deg)",
    direction: "Sayıya göre sabit (4, 5 veya 6)",
    short: "Cebirsel polinom f(x) içindeki en büyük x kuvveti.",
    analogy: "Sayı büyüdükçe katsayıları küçültmek için dereceyi artırmak gerekir. Sayı boyutuna uymayan derece seçilirse adayların normu dev kalır ve hiç ilişki bulunamaz.",
    example: "Bu projede c150–c200 arası deg=5, c210–c240 arası deg=6 kullanıldığı params.cNNN'den okunarak düzeltildi.",
  },
  {
    term: "Skew",
    direction: "Polinoma özel denge sayısı",
    short: "Eleme dikdörtgeninde x (genişlik) ve y (yükseklik) oranını dengeleyen ölçek çarpanı.",
    analogy: "Dikdörtgen bir ızgarada en çok küçük sayının düştüğü en-boy oranını ayarlar. Ropt çalıştırılmamış ham polinomlarda skew satırı yoktur ve las/glas SIGFPE hatasıyla çöker.",
    example: "rsa240.poly dosyasında skew ≈ 209090 değerindedir.",
  },
  {
    term: "Murphy-E",
    direction: "Yüksek = Daha iyi",
    short: "Bir polinom çiftinin eleme sırasında ne kadar yüksek verimle pürüzsüz sayı üreteceğini tahmin eden kalite puanı.",
    analogy: "İki farklı .poly dosyasını saatlerce GPU'ya sokmadan hangisinin daha hızlı sonuç vereceğini önceden söyleyen karne notudur.",
    example: "rsa240.poly için Python hesabımız 7.4098e-13, CADO referansı 7.41e-13 (%0.0 fark) verdi.",
  },
  {
    term: "alpha (poly0/poly1)",
    direction: "Daha negatif = Daha iyi",
    short: "Polinomun ürettiği değerlerin küçük asallara (2, 3, 5, 7...) ortalamadan ne kadar daha sık bölünebildiğini ölçen kök özelliği puanı.",
    analogy: "Negatif alpha 'bereketli' polinom demektir; yani ürettiği sayılar küçük asal çarpanlara normal rastgele sayılardan daha kolay parçalanır.",
    example: "rsa240.poly'de poly1 için alpha = -8.48 ile oldukça güçlü bir değerdir.",
  },
  {
    term: "Polyselect + Ropt",
    direction: "Polinom Üretici",
    short: "Önce N'ye uygun kaba polinomları arayan (polyselect), ardından kökleri kaydırarak alpha ve skew değerini optimize eden (polyselect_ropt) iki aşamalı boru hattı.",
    analogy: "Birinci adım iyi malzeme bulur, ikinci adım ince zımparayla köşeleri düzeltir.",
    example: "Merdiven testinde her yeni N için P <= 200.000 ile saniyeler/dakikalar içinde geçerli polinom üretildi.",
  },
  {
    term: "Factor Base (FB / lim0, lim1)",
    direction: "Yüksek = Daha çok aday & Daha fazla VRAM",
    short: "Elemede kullanılacak lim0 (rasyonel) ve lim1 (cebirsel) sınırlarının altındaki tüm asal sayı ve kök çiftleri tablosu.",
    analogy: "Elekteki delik sayısıdır. Sınır büyüdükçe daha büyük sayılar yakalanır ama tablonun kendisi gigabaytlarca yer kaplayıp GPU belleğini doldurur.",
    example: "c240 için lim1 = 2.1 milyar olduğunda fb1 dosyası 1.64 GB tutar ve GPU'da ~3.8 GiB bellek tüketir.",
  },
  {
    term: "lpb / mfb",
    direction: "Parametre Dengesi",
    short: "lpb: eleme sonrası izin verilen en büyük asal çarpanın bit sınırı (2^lpb). mfb: kofaktörizasyona girebilecek kalan sayının en büyük bit sınırı.",
    analogy: "Elemeden kaçan 1–3 adet 'büyük asalı' sonradan ECM/P-1 ile yakalayabilmek için tanımlanan tolerans kapısıdır.",
    example: "c240'ta lpb=(36, 37) ve mfb=(72, 111) kullanılır.",
  },
  {
    term: "lambda0 / lambda1",
    direction: "Kritik Denge (~mfb / lpb)",
    short: "Eleme normu testinde logaritma eşiğinin katsayısı (eşik = lambda × lpb).",
    analogy: "Süzgeç eşiğini kontrol eder. Parametre dosyasında açık yazılmazsa glas.cpp otomatik +0.3 (yaklaşık +8 bit = 256× fazla aday!) ekler ve GPU tamponunu taşırır. Standart mfb/lpb oranı verimi korurken taşmayı sıfırlar.",
    example: "c195'te default λ=2.96 iken q başına 573K aday ve %100 taşma oldu; mfb/lpb=2.66 ile 0 taşma ve 44/46 CPU parity sağlandı.",
  },
  {
    term: "Q-Sampling (Special-q)",
    direction: "Hızlı Örnekleme",
    short: "Tüm eleme uzayını baştan sona koşmak yerine low, mid ve high bölgelerinden az sayıda special-q örneği alarak toplam süreyi kestirme yöntemi.",
    analogy: "Büyük bir anketi tüm ülkeye yapmak yerine 3 temsili şehirden örneklem almaya benzer.",
    example: "Her merdiven basamağı 3 bölgeden 15'er (toplam 45) special-q üzerinde ölçüldü.",
  },
  {
    term: "ab/s",
    direction: "Yüksek = Daha hızlı",
    short: "Saniyede üretilen benzersiz (a,b) ilişki sayısı (online kopyalar elendikten sonraki net verim).",
    analogy: "glas-gpu ile las'ın kopya eleme yöntemi farklı olduğu için adil karşılaştırma her ikisinde de (a,b) çifti benzersizliğine göre yapılır.",
    example: "c150'de 148.7 ab/s, c210'da 119.8 ab/s (best_3x+Opt3), c230'da stok 1.79 ab/s → c230_best+Opt3 ile 4.48 ab/s ölçüldü.",
  },
  {
    term: "Oran (GPU/CPU)",
    direction: "Yüksek = GPU daha avantajlı",
    short: "Aynı special-q örneklerinde GPU ab/s hızının 8 çekirdekli CPU las ab/s hızına bölümü.",
    analogy: "1.0× eşit hız demektir; 0.8× altı başarısız sayılır. Merdivende ölçülen her adımda GPU belirgin biçimde önde çıktı.",
    example: "c150–c190 arasında oran 1.31× ile 13.30× arasında ölçüldü.",
  },
  {
    term: "Overflow (Taşma)",
    direction: "0 = İdeal (%5 üstü FAIL)",
    short: "Bir special-q sırasında GPU'daki geçici survivor tamponunun (chunk/64) dolması ve glas-gpu'nun o q'yu yavaş CPU çekirdeğine geri atması.",
    analogy: "Kasa sırası taşınca müşterilerin manuel işleme alınması gibidir; %100 taşma olursa 7 CPU işçisi aynı anda RAM'i doldurup sistemi kilitler.",
    example: "Doğru lambda ile c150–c190 ve c210–c230 basamaklarının tamamında overflow = 0 oldu.",
  },
  {
    term: "GPU Slot & Chunk",
    direction: "Bellek Bölümü",
    short: "Chunk (2^K): GPU'nun tek seferde taradığı (a,b) alan parçası. Slot: GPU içinde aynı anda açık tutulan çalışma yuvası sayısı.",
    analogy: "FB belleğe yüklendikten sonra kalan boş VRAM'in %80'ine kaç çalışma tezgâhı sığarsa o kadar slot açılır (6 → 1). Tek slot (chunk_min = 2^24) bile bütçeye sığmazsa kart durur.",
    example: "c230'da 1 slot × 3.68 GB sığdı; c240'ta 1 slot 5.00 GiB istedi ama bütçe 3.21 GiB kaldı.",
  },
  {
    term: "Boş VRAM (Headroom)",
    direction: "Pozitif = Güvenli pay",
    short: "GPU en yoğun eleme anındayken kart üzerinde hâlâ boşta duran gerçek bellek (GiB).",
    analogy: "Aracın hararet/yakıt emniyet payıdır. 0'a yaklaştıkça bir sonraki büyük basamakta bellek taşması kesinleşir.",
    example: "c210'da 1.04 GiB, c220'de 1.81 GiB, c230'da ise yalnızca 0.84 GiB (861 MiB) boş yer kaldı.",
  },
  {
    term: "Native 1 Hz Log",
    direction: "Donanım Kanıtı",
    short: "WSL'in kendi nvidia-smi çıktısının 0 MiB göstermesi nedeniyle doğrudan Windows tarafındaki nvidia-smi.exe'den saniyede bir toplanan gerçek GPU bellek kaydı.",
    analogy: "c210–c240 arası WSL ölçümleriyle megabaytına kadar birebir eşleşerek duvarın yazılım hatası değil gerçek 8 GB donanım sınırı olduğunu kanıtladı.",
    example: "c210: 6837 MiB, c220: 6045 MiB, c230: 6989–7039 MiB.",
  },
  {
    term: "E' (E-prime)",
    direction: "Yüksek = Daha iyi",
    short: "CADO eprime aracının ürettiği, gerçek eleme alanı ve kök özelliği (alpha) ile birlikte aday polinomun verimini ölçen birleşik kalite skoru.",
    analogy: "Sadece katsayıların küçük olmasına değil, gerçek eleme bölgesindeki küçük asal bereketine göre not veren nihai sınav puanıdır.",
    example: "c230'da stok 1.2049e-11 iken c230_best.poly ile 2.1530e-11 (+%78.68) skoruna çıkıldı ve eleme hızı 2.18× arttı.",
  },
  {
    term: "exp_E (Hızlı Tahmin)",
    direction: "Düşük = Daha iyi (ters ölçek!)",
    short: "gps1 ve sopt çıktılarında basılan beklenen log-norm tahmini; E' skorunun aksine sayı küçüldükçe polinom iyileşir.",
    analogy: "Golf puanı veya yarış derecesi gibidir: daha küçük log-norm, elemede bölünecek sayıların daha küçük kalması demektir.",
    example: "c210 7x en iyi havuzda exp_E 53.58 → 51.81'e, c230 251-aday havuzunda 63.22'ye kadar indi.",
  },
  {
    term: "gps1 (GPU Polyselect Stage-1)",
    direction: "Yüksek aday genişliği = Daha iyi E'",
    short: "Polinom arayışının ilk aşaması olan kafes/çarpışma eşleşmesini ve boyut optimizasyonunu (-sopt-gpu 1) GPU üzerinde yürüten motor.",
    analogy: "Tek bir adayı saatlerce oymak yerine dakikalar içinde yüzlerce kaliteli ham polinom adayı çıkaran yüksek hızlı elek.",
    example: "c230.N üzerinde 258.8 s içinde 251 derece-6 aday üretip en iyi E' adayını +78.68% yukarı taşıdı.",
  },
  {
    term: "gpu-ropt (CUDA Kök Optimizasyonu)",
    direction: "Stage-2'de 15×–16× Hızlanma",
    short: "CADO polyselect_ropt içindeki 1D kök eleme (Stage-2 & Tune) ve toplu Murphy-E / alpha değerlendirmesini GPU'ya taşıyan hibrit motorumuz.",
    analogy: "Polinom adaylarının ince zımparasını tek tek CPU'da yapmak yerine binlerce noktayı aynı anda RTX 5060 paylaşımlı belleğinde hesaplar.",
    example: "8-polinom c210 testinde Stage-2'yi 112.49 s → 7.51 s'ye (14.98×) ve 60s CPU:0 vs GPU:6 polinoma çıkardı.",
  },
  {
    term: "sopt (Boyut Optimizasyonu)",
    direction: "Norm Küçültme",
    short: "Size Optimization — bulunan polinomun katsayılarını (c0..cd) ve skew oranını küçülterek eleme bölgesindeki sayı büyüklüğünü düşüren adım.",
    analogy: "Ağır ve şekilsiz bir yükü küçük, dengeli paketlere bölerek taşımaya benzer.",
    example: "gps1 içinde -sopt-gpu 1 bayrağıyla çalışır; ardından gpu-ropt kökleri kaydırarak alpha'yı iyileştirir.",
  },
  {
    term: "Ramifiye Asal & Hanrot Fallback",
    direction: "Sıfır Hata Güvencesi",
    short: "Polinom diskriminantını bölen (deg(gcd(f, f') mod p) > 0) nadir asallar (%1.97) için gpu-ropt'un güvenli CPU Hanrot hesabına düşmesi.",
    analogy: "Otoyoldaki işlerin %98'ini hızlı şeritten GPU'da geçirip özel kavşak gerektiren %2'lik kısmı uzman CPU rutinine devretmeye benzer.",
    example: "57.366 MurphyE değerlendirmesinde 0 uyuşmazlık ve max_rel_err = 1.873e-12 doğruluk verdi.",
  },
  {
    term: "glas-gpu-opt (Opt 3A & Opt 3B)",
    direction: "Stok Kod Değişmeden +%7.8..+16.0",
    short: "Stok sieve_core_gpu.cu dosyasına dokunulmadan üretilen; resieve_small (Opt 3A) ve filter_prime (Opt 3B) çekirdeklerini hızlandıran ikili.",
    analogy: "Aracın ana motor bloğunu sökmeden en çok tıkanan iki yardımcı hattı (yakıt filtresi + dönüş hattı) yenilemeye benzer.",
    example: "c195'te +%11.11, c210_rw16'da +%7.81, c230'da +%14.6–%16.0 hızlanma sağladı.",
  },
  {
    term: "resieve_small & 32-bit qinv (Opt 3A)",
    direction: "1.50×–2.53× Hızlı Resieve",
    short: "Küçük asal bölenleri adaylarda geri ararken 64-bit bölme/magic yerine 32-bit modüler ters (v * qinv <= qmax) kullanan hızlandırma.",
    analogy: "Uzun bölme yapmak yerine sayıyı tek bir 32-bit çarpma ve kıyaslamayla tam bölünüp bölünmediğini anında yakalar.",
    example: "c210_rw16'da resieve_s süresini 2.985 s → 1.180 s'ye (2.53×) indirdi.",
  },
  {
    term: "filter_prime & VRAM Kuyrukları (Opt 3B)",
    direction: "Sıfır Warp Sapması",
    short: "Bekleyen asallık testlerini PCIe host belleğinden okumak yerine GPU VRAM'inde d_mr64, d_mr96 ve d_mr128 kuyruklarına ayıran tasarım.",
    analogy: "Farklı boyuttaki paketleri tek karışık bantta bekletmek yerine 3 ayrı temiz şeride ayırarak tüm GPU iş parçacıklarını eşzamanlı çalıştırır.",
    example: "GPU filter süresini c210_rw16'da 3.01 s → 1.56 s'ye (1.93×), c210_lpb33_34'te 2.09 s → 0.88 s'ye (2.38×) düşürdü.",
  },
  {
    term: "GLAS_FLT_HOST_MR (0 vs 1)",
    direction: "CPU Boşluğuna Bağlı Seçim",
    short: "Bekleyen Miller-Rabin asallık testlerinin GPU'da mı (0) yoksa 8 CPU işçisinde mi (1) yapılacağını belirleyen bayrak.",
    analogy: "CPU işçileri boşsa işi onlara verip GPU çekişmesini sıfırlamak hızlandırır; ama CPU zaten doluysa işi CPU'ya atmak darboğaz yaratır.",
    example: "CPU doygun c210_rw16'da hmr=0 (119.84 ab/s) kazandı; CPU boşluğu olan c195 (%+11.1) ve c230'da (%+14.6) hmr=1 kazandı.",
  },
  {
    term: "GLAS_COFAC_ADAPT & Parite",
    direction: "0 = Sabit Referans",
    short: "Normalde CPU kuyruğu dolunca adayların GPU ECM'e kaymasını yöneten uyarlamalı yönlendiriciyi parite testleri için CPU'ya sabitleyen ayar.",
    analogy: "İki farklı çekirdeği kıyaslarken rüzgârın (rastgele ECM eğrilerinin) sonucu değiştirmemesi için ölçümü rüzgârsız tünelde yapmaya benzer.",
    example: "-ncurves0 0 + GLAS_COFAC_ADAPT=0 ile hem c195 (80) hem c210 (219) için sym_diff = 0 ve cof_diff = (0,0) doğrulandı.",
  },
  {
    term: "GLAS_FILL_* & GLAS_BUCKET_SLAB",
    direction: "Yerleşik Düğmeler Platoda",
    short: "glas-gpu içinde fill aşamasının pencere boyunu (RW), kümelenmesini, slab düzenini ve taşıma modunu değiştiren ortam değişkenleri.",
    analogy: "Fabrikadaki ince ayar vanaları gibidir; ama Cognition ekibi varsayılanları zaten optimuma yakın ayarladığı için büyük ek kazanç kalmamıştır.",
    example: "15 farklı kombinasyon tarandı; c195'te >=%2 kazanç çıkmadı, c210'da 49q × 2 tekrar farkı %1.3–%1.8 sınırında kaldı.",
  },
  {
    term: "SMEM & sm_120 vs H100/B200",
    direction: "100 KB/SM vs 228 KB/SM",
    short: "Shared Memory — GPU içindeki her SM çekirdeğinin çok hızlı yerel belleği. region_kernel 76.528 KB SMEM ister.",
    analogy: "100 KB masaya 76.5 KB'lık bir kutudan ancak 1 tane sığar (%66.7 doluluk); ama H100/B200'ün 228 KB'lık masasına aynı kutudan 2 tane rahat sığar.",
    example: "libcudart.so RTX 5060 sm_120 için 102,400 B SMEM ve 1536 thr/SM ölçtü; region_kernel tavanı yalnızca tüketici kartına özgüdür.",
  },
  {
    term: "Chunk Eğimi (GLAS_GPU_SLOTS=1)",
    direction: "fill ∝ 1 / chunk (R²=0.995)",
    short: "Slot sayısını 1'e kilitleyip chunk boyutunu 2^28 → 2^22 küçültünce fill süresinin sweep sayısıyla doğrusal artması.",
    analogy: "Küçük tepsi (2^24) kullanıldığında 131M asallık listenin tamamını 128 kez baştan taramak gerekir; dev tepside (2^31) tek sefer yeter.",
    example: "OLS: fill_s = 2.2321 + 0.03318 × sweeps (R²=0.994972) → 2^31/2^24 fill oranı 0.350×; c230'da fill'in %77.5 olması 8 GB VRAM kısıtıdır.",
  },
  {
    term: "GPU-Gün & Kofaktörizasyon (facul)",
    direction: "Düşük GPU-Gün = Ucuz Bulut",
    short: "Elemede kalan 2–3 büyük asalı ayıran CPU/GPU ECM+P1 adımının (facul) toplam maliyeti ve tüm eleme işinin 1 GPU'daki eşdeğer gün süresi.",
    analogy: "Toplam yolculuk süresi yalnızca yol hızına (ab/s) değil, gidilecek toplam mesafeye (target_rels) ve varıştaki gümrük kontrolüne (facul) de bağlıdır.",
    example: "c210'da 318.4 → 177.85 GPU-gün (-%44.1), c230'da ise 14,556.8 → 5,826.5 GPU-gün (-%60.0) elde edildi.",
  },
  {
    term: "H100 SXM5 (sm_90, 228 KB/SM)",
    direction: "Faz 4 Canlı Bulut Doğrulaması",
    short: "Lambda Cloud üzerinde 132 SM, 233,472 B SMEM/SM, 50 MiB L2 ve 79.18 GiB HBM3 sunan veri merkezi GPU düğümü.",
    analogy: "Tüketici 8 GB RTX 5060'ın aksine H100 aynı anda 6–8 dev slot açabildiği için c230'da 11.2× sıçrama verdi ve resmi RSA-240/250 basamaklarını 0 overflowla çalıştırdı.",
    example: "H100 üzerinde c230_best: 49.96 ab/s (521.8 gün), gpu-ropt e3: 2.18×, c210 Opt3: +%5.25.",
  },
  {
    term: "RSA-240 & RSA-250",
    direction: "Kamuya Açık Dünya Rekoru Basamakları",
    short: "CADO-NFS ile çözülmüş 795-bit (RSA-240) ve dünyada kamuya açık kırılmış en büyük yarı-asal olan 829-bit (RSA-250) sayıları.",
    analogy: "Kendi uydurduğumuz küçük testler yerine gerçek literatür rekoru polinomlarıyla H100 hızını ölçmek için kullanıldı.",
    example: "H100'de resmi RSA-240 32.35 ab/s (+%2.72 opt_hmr0), resmi RSA-250 24.64 ab/s (+%18.12 HOST_MR) verdi.",
  },
  {
    term: "Amdahl Taşınabilirlik Modeli",
    direction: "Açık Aritmetik & Çifte Sayım Yasağı",
    short: "Polinom (%8), eleme (%80) ve lineer cebir (%12) faz ağırlıklarını kullanarak yerel kazançların uçtan uca toplam süreye etkisini hesaplayan formül.",
    analogy: "Bir alt aşamayı 2× hızlandırmak, tüm programın 2× hızlanması demek değildir; her parçanın payı oranında katkı verir.",
    example: "T_yeni = w_poly/S_poly + w_sieve/(s_opt3·s_E·s_reg) + w_la/S_la → Muhafazakâr -%4.6, Beklenen -%9.3, Ölçülen H100 -%5.2.",
  },
  {
    term: "Çoklu-Slot (Multi-Slot) Örtüşme",
    direction: "8-Slot H100 Çaprazlaması",
    short: "H100 gibi dev VRAM'li kartlarda 6–8 GPU stream'inin paralel çalışmasıyla fill/region süresinin küçük resieve/filter süresini gizlemesi.",
    analogy: "Tek kasalı markette kasa hızlandırması hemen fark edilirken, 8 paralel kasalı hipermarkette küçük bir sayaç senkronizasyonu kazancı gölgeleyebilir.",
    example: "c210 (+%5.25) ve RSA-240 (+%2.72) artıda kalırken, 8-slot c230'da opt_hmr0 -%1.3'te kaldı.",
  },
];

export const MATH_MODELS = [
  {
    step: 1,
    id: "squares",
    title: "Büyük Resim: İki Kare Farkı ve GNFS Mantığı",
    targetView: "ladder",
    highSchoolIdea: "Liseden bildiğimiz a² − b² = (a − b)(a + b) özdeşliği tüm GNFS algoritmasının temel motorudur. Bir N = p × q sayısını doğrudan bölmek yerine, N'ye bölümünden aynı kalanı veren iki kare (x² ≡ y² mod N) bulmaya çalışırız. Eğer x² − y² sayısı N'nin katıysa, (x − y)(x + y) çarpımı N'yi böler; yani (x − y) ile N'nin en büyük ortak böleni (EBOB) bize gizli çarpanlardan birini verir.",
    formula: "x² ≡ y² (mod N)  ve  x ≢ ±y (mod N)  ⇒  EBOB(x − y, N) ∈ {p, q}",
    formulaPlain: "Okunuşu: x ve y sayıları birbirinin aynısı veya eksilisi değilken karelerinin N'ye göre kalanı eşitse, farklarının N ile EBOB'u çarpanı verir.",
    workedExample: "Küçük sayı örneği: N = 77 (= 7 × 11) olsun.\n18² = 324. 324'ün 77'ye bölümünden kalan 16'dır (çünkü 4 × 77 = 308, 324 − 308 = 16).\nÖte yandan 4² = 16'dır! Yani 18² ≡ 4² (mod 77) bulduk.\nŞimdi iki kare farkını kullanalım: 18 − 4 = 14.\nEBOB(14, 77) = 7 → Gizli çarpanı bulduk! (77 / 7 = 11).",
    appMapping: "Uygulamada GPU'nun saniyede topladığı her 'ilişki' (ab/s), işte bu x² ≡ y² denkliğini kuracak yapı taşlarından biridir. Yeterli sayıda ilişki toplandığında lineer cebir bunları çarparak iki kare farkı oluşturur.",
  },
  {
    step: 2,
    id: "polyselect",
    title: "Polinom Seçimi (Polyselect + Ropt): Sayıyı Taban Açılımıyla Küçültmek",
    targetView: "poly",
    highSchoolIdea: "Onluk sistemde 243 sayısını 2·10² + 4·10 + 3 diye yazarız. GNFS'de N sayısını çok büyük tek bir sayı olarak ele almak yerine, seçtiğimiz bir m tabanına göre basamaklara ayırıp bir polinom f(x) yazarız. Böylece f(m) = N olur ve x − m polinomuyla f(x) polinomu mod N altında aynı köke bağlanır. Bu sayede 200 haneli sayılar yerine 30–50 haneli çok daha küçük normlarla çalışabiliriz.",
    formula: "N = c_d·m^d + … + c_1·m + c_0  ⇒  f(m) ≡ 0 (mod N)   ve   g(x) = Y_1·x + Y_0",
    formulaPlain: "Okunuşu: Seçilen m kökünde f(x) ve g(x) polinomları mod N'de sıfırlanır; (a, b) çiftleri için iki tarafta küçük F(a,b) ve G(a,b) sayıları üretir.",
    workedExample: "Küçük sayı örneği: N = 143 olsun ve taban olarak m = 5 seçelim.\n143 = 1·5³ + 0·5² + 3·5 + 3 = 125 + 15 + 3.\nYani f(x) = x³ + 3x + 3 ve g(x) = x − 5 seçersek, x = 5 noktasında f(5) = 143 ≡ 0 (mod 143) ve g(5) = 0 olur!\n143 gibi bir sayı yerine katsayıları 1 ve 3 olan minik bir polinomla çalışmaya başladık.",
    appMapping: "Polinom & Murphy-E sekmesindeki .poly dosyalarında gördüğünüz c0..c6 ve Y0, Y1 satırları tam olarak bu iki polinomun katsayılarıdır. Polyselect aday üretir; Ropt kökleri kaydırarak katsayıları küçültür ve skew oranını ekler.",
  },
  {
    step: 3,
    id: "murphye",
    title: "Pürüzsüzlük, Dickman ρ(u) ve Murphy-E Kalite Skoru",
    targetView: "poly",
    highSchoolIdea: "Bir sayının tüm asal çarpanları belirlediğimiz B sınırından küçükse o sayıya 'B-pürüzsüz' denir. Sayı büyüdükçe pürüzsüz olma ihtimali şaşırtıcı derecede hızla düşer. Lise logaritma oranıyla u = ln(Sayı) / ln(B) dersek, bu olasılığı Dickman rho ρ(u) fonksiyonu verir. İyi bir polinom bu 'Sayı'yı (normu) küçülterek u'yu düşürür ve olasılığı katlar.",
    formula: "u = ln(X) / ln(B)   |   P(X, B-pürüzsüz) ≈ ρ(u)   |   E = (1/K) ∑ ρ(vf_i) · ρ(vg_i)",
    formulaPlain: "Okunuşu: u oranı ne kadar küçükse, sayının küçük asallara bölünebilme olasılığı ρ(u) o kadar yüksektir. Murphy-E, eleme bölgesi boyunca iki tarafın ortalama başarısını hesaplar.",
    workedExample: "B = 10 sınırı için iki komşu sayıya bakalım:\n• 60 = 2² × 3 × 5 → Tüm asallar ≤ 10, yani pürüzsüz (İŞE YARAR!).\n• 62 = 2 × 31 → İçinde 31 > 10 var, pürüzsüz DEĞİL (ÇÖP).\nOlasılık farkı: u = 3 iken ρ(3) ≈ %4.86 (yaklaşık 21 sayıdan 1'i), u = 6 iken ρ(6) ≈ %0.00196 (yaklaşık 51.000 sayıdan 1'i)!\nYani sayının büyüklüğünü yarıya indirmek (u: 6 → 3), verimi 2.500 kat artırır. Aşağıdaki Deney A simülatöründe bunu canlı deneyebilirsiniz.",
    appMapping: "gnfs_optimizer.py (ve arayüzdeki 'Murphy-E hesapla' butonu) CADO'nun alpha(poly0/poly1) düzeltmesini alır, K=1000 açıda normu hesaplar ve Dickman ρ(vf)·ρ(vg) ortalamasını çıkarır.",
  },
  {
    step: 4,
    id: "log_sieve",
    title: "Kafes Elemesi, Logaritma Hilesi ve Special-q",
    targetView: "sampling",
    highSchoolIdea: "Milyarlarca (a, b) çiftinin her birini milyonlarca asal sayıya tek tek bölmek imkansız derecede yavaştır. Lisede öğrendiğimiz log(A · B) = log(A) + log(B) kuralı burada hayat kurtarır: Çarpma/bölme yerine GPU'nun 8-bitlik tamsayı belleğinde sadece TOPLAMA/ÇIKARMA yapılır! Bir hücredeki toplam, tüm asallar çıkarıldıktan sonra belirlenen eşiğin altına düşerse o nokta 'survivor' (aday) ilan edilir.",
    formula: "log(F(a,b)) − ∑_{p | F(a,b)} log(p)  ≤  Eşik   ⇒   Aday (Survivor)!",
    formulaPlain: "Okunuşu: Sayının yaklaşık büyüklüğünden (log), ona tam bölündüğünü bildiğimiz küçük asalların logaritmalarını çıkarırız; kalan sayı yeterince küçükse aday yakalanır.",
    workedExample: "Sayı = 60 (= 2² · 3 · 5) olsun. log10(60) ≈ 1.78.\nElek 2, 2, 3 ve 5 asallarını görünce hücreden sırasıyla 0.30 + 0.30 + 0.48 + 0.70 = 1.78 çıkarır.\nKalan = 1.78 − 1.78 = 0.00! Hiç bölme yapmadan sadece küçük toplama/çıkarmayla sayının tamamen pürüzsüz olduğu yakalandı.\nSpecial-q ise bu dev alanı milyonlarca küçük, bağımsız q parçasına bölerek GPU'da paralel koşulmasını sağlar.",
    appMapping: "glas-gpu loglarında gördüğünüz 'GPU fill' aşaması asalların logaritmalarını belleğe yazar, 'GPU region' bunları toplar, 'GPU ecm' ise son kalan küçük parçaları çarpanlarına ayırır.",
  },
  {
    step: 5,
    id: "lambda_trap",
    title: "Eşik Matematiği (lpb, mfb, lambda) ve c195 Taşma Dersi",
    targetView: "sampling",
    highSchoolIdea: "Logaritma elemesinde 'kalan en fazla kaç bit olabilir?' sorusunun cevabını lambda × lpb belirler. Bit sayısı üsteldir: Eşiği sadece +8 bit gevşetmek (yaklaşık +0.25–0.30 lambda), adayın geçeceği pencereyi 2⁸ = 256 kat büyütür ve sahte aday seli oluşturur!",
    formula: "Eşik (bit) = min(maxlog2,  λ · lpb,  mfb + 8)   |   glas.cpp default: λ = 0.3 + mfb / lpb",
    formulaPlain: "Okunuşu: Parametre dosyasında açık lambda yazılmadığında glas.cpp otomatik 0.3 ekler. Bu küçük görünen 0.3 artışı eşiği ~8–10 bit şişirir.",
    workedExample: "Gerçek c195 ölçümümüzden canlı kanıt:\n• lpb0 = 32, mfb0 = 85. Standart oran: mfb0 / lpb0 = 85 / 32 = 2.66 (≈ 85 bit).\n• glas.cpp varsayılanı: 2.66 + 0.30 = 2.96 (≈ 93–95 bit, yani +8 bit!).\n• Sonuç: Varsayılan 2.96 ile tek bir q'da 573.182 survivor fışkırdı → GPU tamponu %100 taştı ve CPU fallback WSL RAM'i doldurup OOM yedi.\n• Düzeltme (λ = 2.66): Aynı 5 q'da 0 taşma, 44 relation (CPU las ile 44 vs 46 = %95.7 eşit verim) ve 4.1× hızlanma!",
    appMapping: "Q-Sampling ve ladder_test.py içinde artık açık lambda yoksa otomatik olarak mfb/lpb hesaplanır; böylece hem GPU hem CPU birebir aynı matematiksel eşikle yarışır.",
  },
  {
    step: 6,
    id: "qsampling_proj",
    title: "Tabakalı Örnekleme (Q-Sampling) ve Süre Projeksiyonu",
    targetView: "sampling",
    highSchoolIdea: "Special-q büyüdükçe (aralığın başından sonuna gittikçe) sayıların normu da biraz büyür ve verim hafifçe düşer. Bu yüzden tek bir noktadan hız ölçmek yanıltıcı olur. Aralığı 3 eşit bölgeye (low, mid, high) bölüp her bölgeden ardışık n örnek alarak ağırlıklı ortalama hız hesaplarız.",
    formula: "R_ort = (w_low·R_low + w_mid·R_mid + w_high·R_high)   |   Tahmini Süre = Gerekli İlişki / R_ort",
    formulaPlain: "Okunuşu: Üç bölgenin genişlik ağırlıklı ortalama hızını buluruz. Toplam gereken ilişki sayısını bu hıza bölerek projenin toplam süresini tahmin ederiz.",
    workedExample: "Bir basamakta toplam 300.000 ilişki gereksin.\n• low: 3.0 ab/s, mid: 2.0 ab/s, high: 1.0 ab/s ölçüldüyse ortalama R_ort = (3 + 2 + 1) / 3 = 2.0 ab/s olur.\n• Tahmini toplam süre = 300.000 / 2.0 = 150.000 saniye (~41.7 saat).\nNeden ab_unique? Çünkü CPU las online tekrar elemesi yaparken glas-gpu yapmaz; ikisini aynı (a,b) çifti tekilliğine indirgemek adil tek yöntemdir.",
    appMapping: "Q-Sampling sekmesindeki her koşu run_dir/projection.json dosyasını üretir ve merdiven tablosundaki CPU ab/s, GPU ab/s ve Oran sütunları buradan beslenir.",
  },
  {
    step: 7,
    id: "vram_pnt",
    title: "Asal Sayı Teoremi π(x) ve RTX 5060 Fiziksel VRAM Duvarı",
    targetView: "params",
    highSchoolIdea: "Bir GPU'nun neden c230 (RSA-768)'a sığıp c240 (RSA-240)'ta durduğunu anlamak için 'x'e kadar kaç tane asal sayı vardır?' sorusunu sorarız. Asal Sayı Teoremi'ne göre bu sayı yaklaşık x / ln(x) kadardır. Factor Base sınırları (lim0, lim1) milyarlara çıktığında bu asalların kök listesi GPU VRAM'inin yarısını önceden yutar.",
    formula: "π(x) ≈ x / ln(x)   |   Bütçe = 0.8 × (VRAM_boş − FB_belleği)   |   Gereken: Slot ≥ Bütçe ⇒ DUR!",
    formulaPlain: "Okunuşu: Önce lim0 ve lim1 altındaki tüm asallar GPU'ya yüklenir. Kalan boş belleğin %80'i minimum 1 çalışma slot'una yetmezse işlem başlamaz.",
    workedExample: "RSA-240 (c240) için gerçek hesap:\n• lim0 = 1.8 milyar ⇒ π(1.8G) ≈ 84.4 milyon asal.\n• lim1 = 2.1 milyar ⇒ π(2.1G) ≈ 97.8 milyon asal.\n• Toplam ~182.2 milyon girdi GPU'ya yüklenince CUDA context ile birlikte ~3.8 GiB yer kaplar.\n• RTX 5060 (7.96 GiB) üzerinde kalan boş alan ~4.01 GiB → %80 bütçesi = 3.21 GiB.\n• Ama c240'ın en küçük çalışma yuvası (chunk 2^24) bile 5.00 GiB istiyor! (3.8 + 5.0 = 8.8 GiB > 7.96 GiB → Fiziksel duvar).",
    appMapping: "Aşağıdaki Deney B simülatörü ve 'Bulut GPU' sekmesi, tam olarak bu π(x) formülünü RTX 5060 ölçümlerimizle birleştirerek 8 / 24 / 48 / 80 GB kart uygunluğunu hesaplar.",
  },
  {
    step: 8,
    id: "chunk_law",
    title: "1/chunk Tarama Yasası ve H100/B200 Ölçeklenme Modeli",
    targetView: "journal",
    highSchoolIdea: "Varsayılan (GLAS_FILL_CARRY=0) elemede GPU her yeni chunk dilimine geçerken tüm Factor Base tablosunu baştan tarar. Eğer eleme alanımız 2^31 ise ve 8 GB VRAM bizi 2^24 chunk'a (128 dilim) zorluyorsa, büyük asalların çoğu tek hit bile üretmese GPU listeyi 128 kez yürümek zorunda kalır. Süreyi faydalı iş (a) ve tarama yükü (b · sweep) diye ayırınca bulut GPU kazancı netleşir.",
    formula: "fill_s = a + b · (2^A / chunk)   |   R² = 0.994972   (a = 2.2321 s, b = 0.03318 s/sweep)",
    formulaPlain: "Okunuşu: fill süresi sabit bir alan işi (a) ile chunk küçüldükçe artan tarama sayısının (b × sweeps) toplamıdır.",
    workedExample: "c210_lpb33_34 (GLAS_GPU_SLOTS=1, 17q) üzerinde ölçülen 4 nokta:\n• chunk 2^28 (8 sweep): fill = 1.95 s, region = 1.89 s\n• chunk 2^26 (32 sweep): fill = 3.26 s, region = 2.13 s\n• chunk 2^24 (128 sweep): fill = 7.24 s, region = 1.98 s\n• chunk 2^22 (512 sweep): fill = 19.04 s, region = 1.98 s\nregion sabit kalırken fill 9.8× büyüdü! 1 sweep (2^31) ekstrapolasyonu 2.265 s vs 128 sweep 6.479 s = 0.350× (-%65.0 fill).",
    appMapping: "Çalışma Günlüğü sekmesindeki Chunk Eğimi tablosu, c230 (131.5M FB)'deki %77.5'lik fill maliyetinin neden H100/B200'de buharlaşacağını kanıtlar.",
  },
  {
    step: 9,
    id: "opt3_qinv",
    title: "32-bit qinv Bölünebilirlik Hilesi ve Sıfır-Sapmalı GPU Asallık (Opt 3A/3B)",
    targetView: "journal",
    highSchoolIdea: "Bir v sayısının tek bir q asalı ile tam bölünüp bölünmediğini test etmek için bölme veya kalan alma (v % q == 0) pahalıdır. Ama q tek olduğundan 2^32'ye göre bir modüler tersi qinv (q · qinv ≡ 1 mod 2^32) vardır. v sayısını qinv ile çarpınca (32-bit taşmayla!), q'nun tüm katları [0, ⌊(2^32−1)/q⌋] aralığına sıkışır; diğer hiçbir sayı bu küçük aralığa düşmez!",
    formula: "q | v   ⇔   (v · q⁻¹ mod 2³²)  ≤  ⌊(2³² − 1) / q⌋ = qmax",
    formulaPlain: "Okunuşu: Tek q ile bölünebilirlik testi pahalı 64-bit bölme yerine tek bir 32-bit çarpma ve <= kıyaslamasına indirgenir.",
    workedExample: "Küçük saat aritmetiği (2³² yerine 2⁴ = 16 seçelim), q = 3 olsun:\n• 3'ün mod 16 tersi qinv = 11'dir (çünkü 3 × 11 = 33 ≡ 1 mod 16).\n• Sınır qmax = ⌊15 / 3⌋ = 5.\n• Test v = 9 (katı): 9 × 11 = 99 ≡ 3 (mod 16) ≤ 5 → BÖLÜNÜR!\n• Test v = 10 (değil): 10 × 11 = 110 ≡ 14 (mod 16) > 5 → BÖLÜNMEZ!\nOpt 3B ise aynı mantıkla bekleyen asallık adaylarını 64/96/128-bit ayrı VRAM kuyruklarına dizerek warp sapmasını sıfırlar.",
    appMapping: "sieve_core_gpu_opt.cu içindeki resieve_small_kernel (Opt 3A) bu yöntemle 2.53×'e kadar hızlandı; filter_prime_{64,96,128} ile birleşince c230'da +%14.6–16.0 çekirdek kazancı verdi.",
  },
];

/* Exact piecewise Dickman rho(u) via recursive quadrature u*rho'(u) = -rho(u-1) */
export function dickmanRhoApprox(u) {
  if (u <= 0) return 0;
  if (u <= 1) return 1;
  if (u <= 2) return 1 - Math.log(u);

  const step = 0.01;
  const maxN = Math.ceil(u / step);
  const rho = new Float64Array(maxN + 1);
  for (let i = 0; i <= maxN; i++) {
    const x = i * step;
    if (x <= 1) {
      rho[i] = 1;
    } else if (x <= 2) {
      rho[i] = 1 - Math.log(x);
    } else {
      // rho(x) = (1/x) * integral_{x-1}^{x} rho(t) dt  (trapezoidal rule)
      const startIdx = i - Math.round(1 / step);
      let area = 0.5 * (rho[startIdx] + rho[i - 1]);
      for (let j = startIdx + 1; j < i - 1; j++) area += rho[j];
      area *= step;
      // Add last tiny half-step iteratively once
      const approxVal = area / (x - 0.5 * step);
      rho[i] = Math.max(0, (area + 0.5 * approxVal * step) / x);
    }
  }
  const idx = Math.min(maxN, Math.max(0, Math.round(u / step)));
  return rho[idx];
}

export function estimateVramModel(lim0, lim1) {
  const pnt = (x) => (x > 2 ? x / Math.log(x) : 0);
  const pi0 = pnt(lim0);
  const pi1 = pnt(lim1);
  const totalEntries = pi0 + pi1;
  const fbGb = 0.75 + (totalEntries * 18.5) / (2 ** 30);
  const minSlotGb = 0.45 + (totalEntries * 24.5) / (2 ** 30);
  const totalMinGb = fbGb + minSlotGb;
  const recGpuGb = fbGb + minSlotGb / 0.8;
  return {
    pi0,
    pi1,
    totalEntries,
    fbGb,
    minSlotGb,
    totalMinGb,
    recGpuGb,
    fits: {
      g8: recGpuGb <= 7.8,
      g24: recGpuGb <= 22.5,
      g48: recGpuGb <= 46.0,
      g80: recGpuGb <= 78.0,
    },
  };
}

export const STARTER_SCENARIOS = [
  {
    id: "inspect_wall",
    title: "1. RSA-768 vs RSA-240 sınırını incele (Sıfır işlem yükü)",
    duration: "~5 sn · Sadece okuma",
    desc: "8 GB RTX 5060'ın başardığı en büyük adım olan c230 ile donanım duvarına çarpan c240 farkını sağ panelde yan yana görün.",
    view: "ladder",
    buttonText: "c240 Duvarını Aç",
    basamak: "c240",
  },
  {
    id: "murphy_rsa240",
    title: "2. RSA-240 polinomunun Murphy-E kalitesini doğrula",
    duration: "~1 sn · Hafif CPU",
    desc: "Polinom & Murphy-E sekmesinde rsa240.poly dosyasını açıp gerçek CADO alpha ve Murphy-E skorunu referans değerle kıyaslayın.",
    view: "poly",
    buttonText: "Polinom Ekranına Git",
    polyName: "rsa240.poly",
  },
  {
    id: "safe_qsampling",
    title: "3. Güvenli mini GPU Q-Sampling denemesi yap",
    duration: "~10 sn · RTX 5060 GPU",
    desc: "c195.poly üzerinde blok başına sadece q=3 ile güvenli ve hızlı bir GPU eleme ölçümü başlatmaya hazır form açar (başlatmak için düğmeye siz basarsınız).",
    view: "sampling",
    buttonText: "Q-Sampling Formunu Hazırla",
    preset: "c195",
    polyName: "c195.poly",
    nq: 3,
  },
  {
    id: "inspect_phase3",
    title: "4. Faz 4 H100 Doğrulaması, Amdahl & Makale Taslağını İncele",
    duration: "~5 sn · Sadece okuma",
    desc: "Çalışma Günlüğü sekmesinde RTX 5060 + H100 SXM5 (RSA-768, RSA-240, RSA-250) tablolarını, Amdahl modelini ve Bilimsel Makale (v1.0) taslağını inceleyin.",
    view: "journal",
    buttonText: "Çalışma Günlüğünü Aç",
  },
];

export function explainRungPlain(r) {
  if (!r) return "";
  const gd = r.glas_detail || {};
  const nh = r.native_host || {};
  const gr = Number(r.gpu_unique_rels_s || 0);
  const cr = Number(r.cpu_unique_rels_s || 0);
  const yr = r.yield_ratio ? Number(r.yield_ratio) : null;
  const freeGb = r.vram_headroom_gb ? Number(r.vram_headroom_gb) : null;

  if (r.durum === "PASS") {
    let speedPart = `GPU bu ${r.n_digits} basamaklı basamakta sıfır taşmayla saniyede ${gr.toFixed(2)} geçerli (a,b) ilişkisi üretti.`;
    if (yr && cr > 0) {
      speedPart = `GPU bu ${r.n_digits} basamaklı basamakta 8 çekirdekli CPU'dan ${yr.toFixed(1)} kat daha hızlı çalıştı (${gr.toFixed(2)} vs ${cr.toFixed(2)} ab/s) ve hiç taşma olmadı.`;
    }
    let memPart = "Bellek kullanımı güvenli aralıkta kaldı.";
    if (nh.native_peak_used_mb || gd.vram_peak_mb) {
      const peak = nh.native_peak_used_mb || gd.vram_peak_mb;
      memPart = `RTX 5060 üzerinde tepe ${peak} MiB bellek kullandı${freeGb !== null ? ` (kartta ${freeGb.toFixed(2)} GiB boş yer kaldı)` : ""}.`;
    } else if (r.basamak === "c230") {
      memPart = "Karttaki son güvenli sınırdaydı (0.84 GiB boş VRAM).";
    }
    return `${speedPart} ${memPart}`;
  }

  if ((r.fail_sebebi || "").startsWith("VRAM")) {
    return `Bu basamak (RSA-240) kartın fiziksel 8 GB belleğine sığmadı: Asal tablosu GPU'ya yüklendikten sonra sadece ${r.slot_budget_gb} GiB boş bütçe kaldı, ancak en küçük çalışma yuvası bile ${r.slot_need_gb} GiB istiyor. Çözüm için en az 16–24 GB VRAM'li bir ekran kartı gerekir.`;
  }

  if ((r.fail_sebebi || "").includes("overflow")) {
    return `Bu basamakta parametre dosyasında açık lambda değeri tanımlı olmadığı için glas-gpu varsayılan +0.3 ekledi ve GPU aday tamponu %100 taştı. Standart mfb/lpb lambda oranı verildiğinde aynı polinomun 0 taşma ve %95.7 CPU verim eşliğiyle çalıştığı ayrıca doğrulandı.`;
  }

  return `Bu basamak başarısız oldu: ${r.fail_sebebi || "Bilinmeyen neden"}.`;
}
