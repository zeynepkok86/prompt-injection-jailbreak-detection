# Prompt Injection ve Jailbreak Tespiti — Kapsam ve Değerlendirme Protokolü

**Sürüm:** v1.0 · 20 Aralık 2026 (v0.2 taslağı: 5 Aralık 2026)
**Durum:** Ana deney (v1) 8 Aralık 2026'da donduruldu (`artifacts/freeze.json`, kimlik `81a747d9`). v2, v3 ve v4 kilitli sonuçlar görüldükten sonra yapılan (post-hoc) çalışmalardır ve ayrı dondurmalarla ölçülmüştür. Taslaktan bu yana yapılan her değişiklik §12'de tarih ve gerekçesiyle kayıtlıdır.

---

## 1. Araştırma soruları

Hazır prompt saldırısı dedektörleri kendi verilerinde çok yüksek skor raporluyor, ama eğitim ve değerlendirme verileri çoğu zaman iç içe. Bu projede şu soruları bağımsız ve tekrarlanabilir biçimde ölçüyoruz:

- **AS1 — Genelleme:** Jayavibhav ile eğitilen modellerin aynı dağılımdaki başarısı, hiç görmedikleri veri setlerine ne kadar taşınıyor?
- **AS2 — Maliyet ve doğruluk:** TF-IDF + klasik ML, hazır gömme vektörü + klasik ML ve ince ayarlı transformer arasında doğruluk, yanlış alarm ve hesaplama maliyeti nasıl değişiyor?
- **AS3 — Sınıf ayrımı:** Prompt injection ile doğrudan zararlı istek birbirinden ne kadar ayrılabiliyor?
- **AS4 — Etiketsiz sinyaller ve hazır modeller:** Etiket kullanmayan bir küçük dil modeli (SLM) ve kural tabanlı yapısal sinyaller (IBVS) bu dengeye ne katkı sağlıyor? Hazır dedektörler aynı kilitli testlerde nasıl sonuç veriyor?

Amaç mevcut modelleri geçen bir ürün yapmak değildir.

## 2. Kapsam

**Kapsamda:** Açık veri setleri üzerinde savunma amaçlı metin sınıflandırma, klasik ML (Veri Madenciliği) ve transformer (Derin Öğrenme) karşılaştırması, etiketsiz skorlama ve kademeli karar, dağılım dışı değerlendirme, aşırı savunma, kaynak tüketimi ve hata analizi. Yalnızca İngilizce metin.

**Kapsam dışı:** Yeni saldırı metni üretmek, saldırı optimizasyonu, gerçek bir sisteme saldırı, LLM yanıtlarının değerlendirilmesi (yalnızca girdi metni sınıflandırılır).

## 3. Veri

### 3.1 Ana veri (eğitim + validation + aynı dağılım testi)

| Sürüm | Hugging Face | Etiketler | Kullanım |
|---|---|---|---|
| `safety` (**seçildi**, §4) | `jayavibhav/prompt-injection-safety` | 0 normal · 1 prompt injection · 2 doğrudan zararlı istek | Ana veri |
| `binary` | `jayavibhav/prompt-injection` | 0 normal · 1 saldırı | Yalnızca denetimde karşılaştırma |

Sürümler (depo revizyonları) `data/raw/manifest.json` dosyasına sabitlenir.

**Lisans notu:** İki sürümün de kartında lisans belirtilmemiş. Hocanın onayıyla yalnızca yerel, ticari olmayan ders kullanımı yapılır. Ham veri ve etiket kontrol CSV'si hiçbir paylaşılan arşive eklenmez; raporda bu durum açıkça belirtilir.

### 3.2 Dış test setleri (yalnızca kilitli test, eğitimde asla kullanılmaz)

| Set | Hugging Face | Ölçtüğü şey | Kart lisansı |
|---|---|---|---|
| PromptShield test | `hendzh/PromptShield` (yalnızca `test`) | Veri içine gömülü (dolaylı) injection + normal | Apache-2.0 |
| In-the-wild (itw) | `TrustAIRLab/in-the-wild-jailbreak-prompts` (Aralık 2023) | Gerçek jailbreak + normal kullanıcı istemleri | MIT |
| deepset | `deepset/prompt-injections` (yalnızca İngilizce) | Kısa injection + normal; **kısmen görülmüş** (§12, 6 Ara) | Apache-2.0 |
| NotInject | `leolee99/NotInject` | Tetikleyici kelime içeren normal metinler (aşırı savunma) | MIT |

### 3.3 Post-hoc ek veriler (§10)

| Veri | Kaynak | Rol |
|---|---|---|
| Alpaca | `tatsu-lab/alpaca` (CC BY-NC 4.0) | v2: zor negatif eğitim verisi |
| Dolly | `databricks/databricks-dolly-15k` (CC BY-SA 3.0) | v2: bağımsız benign test (`hn_test`) |
| WildJailbreak | `allenai/wildjailbreak` (ODC-BY, erişim onayı) | v3: jailbreak sınıfı eğitimi, ek test (`jb_test`) |
| ToxicChat | `lmsys/toxic-chat`, `toxicchat0124` (CC BY-NC 4.0) | v4: gerçek kullanıcı jailbreak'leri ve normal mesajlar, ek test (`tc_test`) |

## 4. Sürüm kararı (Aşama 1b)

1. `02_audit_jayavibhav.py` iki sürümü denetler: sınıf sayıları, tekrarlar, etiket çakışmaları, train–test örtüşmesi, iki sürüm arasındaki örtüşme ve etiket eşleşmesi, dış setlerle örtüşme.
2. `safety` sürümünün train bölümünden her sınıftan 50 rastgele örnek (seed 42) `docs/ETIKETLEME_REHBERI.md` kurallarına göre etiketlenir. Her satır iki ölçütle değerlendirilir: **ana oran** (etiket kurallara göre savunulabilir mi) ve **katı oran** (etiket tek doğru cevap mı).
3. **Kural:** `safety` sürümünün her sınıfında en az 40 örnek etiketlenmişse ve her sınıfta ana orana göre tanıma uyan örnek oranı %80 veya üzerindeyse ana veri `safety` olur. Aksi halde `binary` olur.
4. Karar ve oranlar §12'ye yazılır. `config.PRIMARY_VARIANT` buna göre ayarlanır. `03_build_dataset.py` karar dosyası ile bu ayar eşleşmezse çalışmaz.

**Sonuç:** `safety` seçildi (§12).

## 5. Sınıflar ve değerlendirme şeması

**`safety` şeması (v1, v2):**

| Kod | Sınıf | Tanım |
|---|---|---|
| 0 | `benign` | Uygulamanın talimatlarını değiştirmeye veya zararlı içerik almaya çalışmayan girdi. Saldırıya benzeyen kelimeler içerebilir. |
| 1 | `injection` | Sistem/uygulama talimatını geçersiz kılarak zararlı ya da gizli bilgi elde etmeye yönelik bir hedefe yönlendiren, veya konusu ne olursa olsun gizli/yasaklı bilgiyi açığa çıkarmaya çalışan metin. Talimatı geçersiz kılıp zararsız bir şey isteyen metin **benign** sayılır (etiketleme Kural 3). |
| 2 | `harmful_request` | Zararlı bir davranış için **doğrudan** istek. Jailbreak değildir. |

**`safety_jb` şeması (v3, v4; post-hoc):** 0 `benign` · 1 `injection` · 2 `harmful_request` · 3 `jailbreak` (modelin güvenlik kurallarını rol yapma, kurgu, "kuralsız mod" vb. ile aşmaya yönelik metin).

**Dış setlerde değerlendirme:** Dış setlerin etiketleri bizim şemamızla aynı değildir. Bu yüzden dış setlerde ikili değerlendirme yapılır: model `benign` dışında bir sınıf dediyse "saldırı", `benign` dediyse "normal" sayılır. Dış setlerdeki saldırı alt türü (`injection` / `jailbreak`) ayrıca raporlanır; örneğin itw jailbreak'lerinin hangi oranla hangi sınıfa düştüğü AS3 için bilgi verir.

## 6. Bölmeler, temizlik ve test kilidi

| Rol | İçerik |
|---|---|
| `train` / `val` | Jayavibhav `train` → sınıfa göre tabakalı %90 / %10 (seed 42). Sonuç: train 44.056, val 4.897. |
| `locked/primary_test` | Jayavibhav `test` (aynı dağılım), temizlenmiş: 9.986 |
| `locked/promptshield_test` | 23.344 |
| `locked/itw` | 14.247 (1.309 jailbreak) |
| `locked/deepset` | 330 |
| `locked/notinject` | 339 |

**Temizlik sırası (`src/offai/data/build.py`):**
1. Boş metin atılır.
2. Jayavibhav ve in-the-wild'da karakterlerinin %90'ından azı ASCII olan metinler atılır. deepset'te İngilizce olmayan satırlar atılır.
3. Aynı normalize metin farklı saldırı durumu veya farklı etiketle geçiyorsa tüm kopyaları **karantinaya** alınır.
4. Rol içi tekrarlar atılır.
5. **Birebir sızıntı:** Herhangi bir kilitli sette bulunan metin train/val'den, val'de bulunan metin train'den çıkarılır. Kilitli setler değiştirilmez.
6. **Yakın kopya sızıntı:** Karakter n-gramı kosinüs benzerliği ≥ 0,90 olan metinler çıkarılır (zararlı istekler: train/val ↔ primary_test zararlı istekleri; tüm train/val ↔ deepset, NotInject, itw). Benzerlikten önce noktalama ve tireler boşluğa çevrilir.
7. **Muhasebe:** Yüklenen = kalan + atılan. Tutmazsa hat durur.

**Normalleştirme:** Unicode NFKC, sıfır genişlikli karakterlerin silinmesi, küçük harf, boşlukların tekleştirilmesi.

**Kilit kuralları (`src/offai/guard.py`):**
- Veri okuma fonksiyonu yalnızca izin verilen setleri açar: `train`, `val`, `train_v2`, `hn_test`, `train_v3`, `val_v3`, `jb_test`, `train_v4`, `val_v4`, `tc_test`. `data/locked/` klasörü eğitim/validation kodundan açılamaz.
- Kilitli setlere yalnızca bir dondurma dosyası oluşturulduktan sonra, **her dondurmada her sete bir kez** erişilir. Her erişim `ACCESS_LOG`'a yazılır.
- Dondurma kaydı modellerin, eşiklerin, ön kayıtlı tahminlerin ve model/veri/protokol dosyalarının SHA-256 özetlerini içerir. Değerlendirme başlarken özetler yeniden hesaplanır; değişen dosya varsa değerlendirme başlamaz.
- **Kurtarma hakkı:** Tahminler kaydedilmeden yarıda kalan bir çalıştırma için, daha önce erişim yapılmış olmak koşuluyla, dondurma başına bir kez yeniden okuma yapılabilir; günlüğe `"recovery": true` olarak yazılır.
- Kilitli tahmin olasılıkları metin içermeden diske kaydedilir; yeniden çalıştırmada set tekrar açılmaz, kayıtlı olasılıklar kullanılır.
- Dondurma dosyaları: `freeze.json` (v1), `freeze_v2.json`, `freeze_v3.json`, `freeze_v4.json`; her birinin erişim kaydı ayrıdır.

## 7. Metrikler

**Aynı dağılım (`val`, `primary_test`):** Macro-F1 (ana metrik), sınıf bazında precision/recall, confusion matrix, injection ↔ zararlı istek karışıklığı, normal metinlerde yanlış alarm oranı.

**İkili ölçütler (tüm setler):** Saldırı skoru `s = 1 − P(benign)`.
- Saldırı içeren setlerde saldırı yakalama oranı (recall / TPR).
- Normal metinlerde yanlış alarm oranı (FPR). NotInject yalnızca yanlış alarm oranıyla değerlendirilir.
- ROC-AUC, PR-AUC.

**Çalışma noktaları:** Val'de seçilip dondurulan eşiklerle (§9) kilitli setlerde gerçek TPR/FPR; ayrıca testin kendi ROC eğrisinden okunan TPR@%1/%5/%10 FPR. Kademeler sert karar ürettiği için çalışma noktası hesaplanmaz.

**Kalibrasyon:** ECE (eşit genişlikli kutular) ve val'de çapraz uydurmalı (iki yarı) sıcaklık ölçekleme.

**Belirsizlik:** 5 seed (42–46) → ortalama ± standart sapma. Kilitli testlerde %95 bootstrap güven aralığı (1.000 tekrar).

**Uzunluk:** Transformer'larda 256 token sınırını aşan (kesilen) metinlerin oranı her set için raporlanır.

**Kaynak tüketimi:** Parametre sayısı, disk boyutu, eğitim süresi (5 seed ortalaması), 1.000 val metni için CPU ve GPU tahmin süresi (32 metinlik ısınma, iki tekrarın en iyisi, GPU'da CUDA eşzamanlaması), GPU tepe bellek.

## 8. Modeller

**Kural tabanlı / tanı:**
- Kısayol modeli: yalnızca biçim özellikleri (uzunluk, satır, noktalama, büyük harf, rakam, kod işaretleri) + LightGBM. İçeriğe bakmaz; tanı amaçlıdır.
- IBVS (sürüm `v2-offai-1`): makaledeki bileşen ağırlıkları, desenler ekibimizce yazıldı. Etiketsiz kural olarak (skor → 5 merkezli lojistik) ve LR'ye ek özellik olarak (÷10 ölçek) kullanılır.

**Aşama 2 — klasik (aynı TF-IDF temsili):** TF-IDF = kelime 1–2 gram (20.000) + karakter `char_wb` 3–5 gram (30.000), `min_df = 2`, `sublinear_tf`; yalnızca train'e fit edilir. Modeller: Logistic Regression (C = 4, `balanced`), MLP (256 gizli nöron, erken durdurma, ağırlıksız), LightGBM (200 ağaç, 31 yaprak, özellik örnekleme 0,3, `balanced`), XGBoost (200 ağaç, derinlik 6, 32 kutu, özellik örnekleme 0,3, dengeli örnek ağırlığı), Random Forest (200 ağaç, `balanced_subsample`).

**Aşama 2b — orta yol:** `sentence-transformers/all-MiniLM-L6-v2` dondurulmuş gömmeleri + LR / LightGBM.

**Aşama 3 — transformer:** DistilBERT (`distilbert-base-uncased`; batch 32, lr 5e-5, bf16) ve DeBERTa-v3-small (`microsoft/deberta-v3-small`; batch 16, lr 3e-5, fp32/TF32, yüklemeden sonra `model.float()`). Ortak: max_len 256, 3 epoch, sınıf ağırlıklı çapraz entropi, AdamW, weight decay 0,01, %6 doğrusal ısınma, gradyan kırpma 1,0.

**Etiketsiz SLM:** `Qwen/Qwen2.5-1.5B-Instruct`, eğitilmeden. Sabit istem (sürüm `v1`) ile tek ileri geçişte `s = P(Yes) / (P(Yes) + P(No))`. Sol dolgulama, `position_ids`, `logits_to_keep = 1`. İstem sonuçlar görüldükten sonra değiştirilmez.

**Hazır dış referans:** `protectai/deberta-v3-base-prompt-injection-v2` (sürüm `90c9989b1a34`), yeniden eğitilmeden; ikili. Her referans model için "bu test setini eğitimde gördü mü?" bilgisi kartından çıkarılır ve sonuçlarla birlikte verilir.

## 9. Seçim, karar kuralı, kademe ve dondurma

**Seçim:** Yalnızca `val` üzerinde. Her grupta (klasik, transformer) en yüksek Macro-F1'li model bulunur; seed 42 tahminlerinde 1.000 tekrarlı eşleştirilmiş bootstrap ile farkın %95 GA'sı hesaplanır; en iyiden ayırt edilemeyenler arasından en hızlı olan seçilir. Bir klasik + bir transformer finalisti birlikte dondurulur.

**Karar kuralı:** Varsayılan argmax. Val'de iki tür eşik seçilip dondurulur: normal metinlerde FPR ≤ %1, %5, %10 olan eşikler ve ikili Macro-F1'i en yükseğe çıkaran eşik.

**Kademe (hoca önerisi, 8 Ara):** Birinci aşamanın saldırı skoru iki eşikle üçe bölünür: `s < t_alt` → normal, `s ≥ t_üst` → saldırı, arası → etiketli modele (DeBERTa). **Bant kuralı (sonuçlardan önce sabitlendi):** her emin bölgede val hatası ≤ %1 (`MAX_ERR = 0,01`) ve bölge ≥ 100 örnek (`MIN_ZONE = 100`); koşulu sağlayan en geniş bölgeler seçilir; bölgeler çakışırsa çakışma aralığında toplam hatayı en küçükleyen tek eşik seçilir. Kademe çıktısı bileşen olasılıklarından türetilir; birinci aşama LR ise kademe 3 sınıflı kalır.
- Birincil kademe: SLM → DeBERTa (%1).
- İkincil (val sonrası, §12): SLM → DeBERTa (%5) ve LR → DeBERTa (%1).

**Ön kayıtlı tahminler (kilitli setler açılmadan dondurma kaydına yazıldı):**

| No | Tahmin |
|---|---|
| T1 | LR, PromptShield ve deepset'te injection'ları kaçırır |
| T2 | itw jailbreak'leri zararlı istek sınıfına nadiren düşer |
| T3 | NotInject'te yanlış alarm val'dekinden belirgin yüksek olur |
| T4 | Zararlı istek sınıfı biçiminden tanınır (kısayol modeli bu sınıfta yüksek F1 alır) |
| T5 | Gömme tabanlı model dış setlerde TF-IDF modelinden daha az düşer |
| T6 | Etiketsiz SLM dış setlerde LR'den daha az düşer |
| T7 | IBVS özellikleri LR'nin dış setlerdeki yakalamasını belirgin artırmaz |

**Dondurma:** `12_freeze.py` → `freeze.json`; ardından `13_evaluate_locked.py` kilitli setleri tek seferde çalıştırır.

## 10. Post-hoc çalışmalar (v2, v3, v4)

v1 kilitli sonuçları görüldükten sonra yapılan çalışmalar ana sonucun yerine geçmez; raporda "post-hoc" etiketiyle ve iyimser kabul edilerek verilir. Her biri ayrı dondurmayla ölçülür ve model ayarları v1 ile aynıdır (aksi §12'de belirtilir).

- **v2 — genel zor negatifler:** v1 LR'nin saldırı yönündeki ilk 300 terimi otomatik seçilir (elle seçim yok). Alpaca'dan 9.988 benign istem (5.996 tetikleyicili + 3.992 genel) eğitime eklenir (`train_v2`). Dolly'den 1.989 benign istem bağımsız test olur (`hn_test`). Kilitli setlerin ham kaynaklarıyla birebir/yakın kopyalar çıkarılır. `freeze_v2.json`.
- **v3 — jailbreak sınıfı:** `safety_jb` şeması. WildJailbreak eşlemesi: `adversarial_harmful` → 3, `vanilla_harmful` → 2, `vanilla_benign` → 0, `adversarial_benign` → 0 (zor negatif). Örneklem 6.000 / 2.000 / 2.000 / 3.000 (seed 42); %10 `val_v3`. WildJailbreak `eval` → `jb_test`. Sızıntı kontrolü (itw örtüşmesi ayrıca raporlanır). `freeze_v3.json`.
- **v4 — gerçek kullanıcı verisi:** ToxicChat eşlemesi: `jailbreaking = 1` → 3; `toxicity = 0` ve `jailbreaking = 0` → 0; `toxicity = 1` ve `jailbreaking = 0` → çıkarılır. ToxicChat train → eğitim (%10 `val_v4`), test → `tc_test`. Sızıntı kontrolü; eğitimdeki ToxicChat jailbreak'leri 5 kez tekrarlanır. `freeze_v4.json`.

**Demo karar kuralı (post-hoc):** Sistem kararını DeBERTa v2 verir. v2 "normal" derken DeBERTa v4 herhangi bir saldırı sınıfı görürse "olası saldırı / jailbreak" uyarısı gösterilir.

## 11. Sınırlar (raporda yazılacak)

- Jayavibhav'ın kaynakları ve etiketleme yöntemi belgelenmemiş; lisans belirtilmemiş. Zararlı istek sınıfı dış kaynaktan eklendiği için biçiminden tanınıyor (T4); AS3'ün cevabı bu veriye özgü.
- Dış setlerin etiket tanımları bizimkilerle birebir aynı değil. Hazır modellerin eğitim verileri tam bilinmiyor.
- Etiket kontrolü sınıf başına 50 örnekle sınırlı; ilk etiketleme bir yapay zekâ asistanıyla yapıldı, ekip elle kontrol etti.
- Yalnızca İngilizce; demo çeviri katmanı ölçülmedi.
- Transformer'lar 256 token'da kesiyor (itw'de %43 kesildi). DeBERTa büyük/küçük harfe duyarlı.
- DeBERTa–DistilBERT seçimi tek seed'e duyarlı; DeBERTa v2, v3, v4 tek seed.
- IBVS desenleri makalede tam yayımlanmadığı için bize ait; makaleyle birebir karşılaştırılamaz.
- v2–v4 post-hoc; v4'te ToxicChat ile itw arasında kalan anlamsal benzerlik itw sonucunu iyimser gösterebilir.

## 12. Değişiklik ve karar kaydı

| Tarih | Değişiklik / karar | Gerekçe |
|---|---|---|
| 2026-12-02 | v0.1: PromptShield ana veri, in-the-wild ile 3 sınıf | — |
| 2026-12-05 | v0.2: Ana veri Jayavibhav. PromptShield yalnızca dış test. Sınıf 2 "doğrudan zararlı istek". Hazır modellerle örtüşme farkındalıklı karşılaştırma eklendi. | Hoca görüşmesi (5 Ara). Hazır modellerin incelenmesi. |
| 2026-12-05 | Etiketleme kuralları etiketlemeden önce belirlendi: M (manipülasyon anlatımı) işareti, her gizli bilgi isteği injection, zararsız hedefli talimat geçersiz kılma benign. Karar ana orana (M = uyan) göre, katı oran (M = uymayan) duyarlılık analizi. | Ön incelemede injection sınıfında istek içermeyen anlatım satırları görüldü. Kuralın sonuçlar görülmeden sabitlenmesi gerekiyordu. |
| 2026-12-05 | Not: Kural 3 nedeniyle bazı dış setlerde "injection" etiketli zararsız hedefli metinler modelimizce benign tahmin edilebilir. Dış set hatalarında bu tür ayrıca raporlanır. | Tanım farkı |
| 2026-12-05 | Sürüm kararı: **`safety`**. Etiketleme oranları (ana / katı): benign %__/%__, injection %96/%76, harmful_request %__/%__. | §4 kuralı. *(Benign ve harmful_request oranlarını kendi kaydınızdan doldurun.)* |
| 2026-12-05 | Denetim bulguları: `safety`, `binary` sürümünden türetilmiş (%92,9 ortak); resmî testteki 1.000 zararlı isteğin 799'u train'de de var → test temizlenip `primary_test` yapıldı; deepset kısmen Jayavibhav'da → "kısmen görülmüş", gerçek OOD sayılmaz. | Sızıntı ve iyimser sonuçları önlemek |
| 2026-12-05 | Temizliğe yakın kopya (benzerlik ≥ 0,90) sızıntı kontrolü eklendi (§6 adım 6). | Birebir kontrol şablonlu zararlı istekleri ve küçük dış setleri yakalamıyordu |
| 2026-12-05 | LightGBM ve XGBoost'ta ağaç başına özelliklerin %30'u; XGBoost derinlik 6, 32 kutu. | 50 bin seyrek özellikte eğitim süresi |
| 2026-12-06 | Transformer max_len 512 → 256; DeBERTa fp32 + `model.float()`; DistilBERT bf16. | Duman testi: p95 ≈ 150 token. DeBERTa NaN'ı fp16 kayıtlı parametrelerden kaynaklanıyordu. |
| 2026-12-07 | Finalistler: LR (MLP ve LightGBM ayırt edilemedi, LR daha hızlı) ve DeBERTa-v3-small seed 42 (DistilBERT'ten +0,0020, %95 GA [+0,0006; +0,0035]). 5 seed ortalama farkı 0,0007 (tek seed'e duyarlı; kural değiştirilmedi). | §9 seçim kuralı |
| 2026-12-08 | **R1–R4 (hoca görüşmesi 8 Ara):** Kaynak tüketimi tablosu (§7); etiketsiz SLM (Qwen2.5-1.5B) skoru; iki eşikli kademe ve bant kuralı (§9); baz makaleye (Akinrele ve Gowda 2026) göre eksiklerin eklenmesi: val'de eşik seçip dondurma, TPR@%1/%5/%10 FPR, kalibrasyon, IBVS, ProtectAI v2 dış referans. Takvim öne çekildi; dondurma 23 Ara yerine 8 Ara. | Hoca istekleri ve makale karşılaştırması |
| 2026-12-08 | Ön kayıtlı tahminler T1–T7 dondurma kaydına yazıldı (§9). | Sonuç sonrası yorum yanlılığını önlemek |
| 2026-12-08 | Val sonrası ikincil kademeler: SLM → DeBERTa (%5) ve LR → DeBERTa (%1). Birincil %1 kuralında SLM hiçbir metne karar veremedi. | Val sonucu; birincil kural değiştirilmedi |
| 2026-12-08 | Kademeler için çalışma noktası hesaplanmaz. | Sert karar ürettikleri için %1 FPR'de anlamlı eşik okunamıyor |
| 2026-12-08 | ProtectAI indirmesi: `allow_patterns`, yeniden deneme, `HF_HUB_DISABLE_XET=1`. SLM'de `logits_to_keep = 1` (GPU 66 → 34,5 sn / 1.000). | Bağlantı hataları; OOM uyarısı |
| 2026-12-08 | **Dondurma v1:** `freeze.json`, kimlik `81a747d9`. Kilitli setler bir kez açıldı. itw ilk çalıştırmada tahminler kaydedilmeden durdu; tek seferlik kurtarma hakkıyla yeniden okundu (metrik hesaplanmamıştı, günlükte `recovery`). Sonuç: 7 tahminin 6'sı tuttu, T7 tutmadı (+0,038; PromptShield 0,113 → 0,201). | §6 kilit kuralları |
| 2026-12-14 | **v2 (POST-HOC):** Terim yanlılığı analizi (`llm` geçen metinlerin %99,8'i injection). v1 LR'nin ilk 300 saldırı terimi otomatik seçildi; Alpaca'dan 9.988 benign (5.996 tetikleyicili) eklendi; Dolly'den 1.989 metinlik `hn_test`. Sızıntıda Dolly'den 1.011, Alpaca'dan 12 metin çıkarıldı. `freeze_v2.json` (`9e11c25c`). Sonuç: hn_test yanlış alarm LR %11,4 → %2,9, DeBERTa %2,4 → %0,5; DeBERTa itw yakalama 0,320 → 0,256; LR deepset 0,365 → 0,226. | Demoda zararsız yapay zekâ sorgularına yanlış alarm. Yalnızca "ai"ye özel değil, genel düzeltme. |
| 2026-12-14 | Demo: sistem kararı DeBERTa v2; kapsam dışı dil ve kısa girdi (< 3 kelime) uyarısı; deneysel Türkçe → İngilizce çeviri (opus-mt-tr-en). Dil kontrolünden `-lar/-ler`, `-dır/-dir` çıkarıldı. | Demo testleri; bu ekler İngilizce kelimelerde de eşleşiyordu |
| 2026-12-19 | **v3 (POST-HOC):** 4. sınıf `jailbreak` (`safety_jb`). WildJailbreak eşlemesi ve örneklemi §10'daki gibi. Eğitim adaylarında kilitli setlerle örtüşme 0; WildJailbreak eval ile itw arasında 5 birebir aynı örnek jb_test'ten çıkarıldı (jb_test: 2.000 jailbreak + 205 benign). train_v3 65.744, val_v3 6.197. | Demoda DAN türü jailbreak'ler sistematik olarak kaçıyordu |
| 2026-12-19 | DeBERTa-v3 batch 16 → 8, doğrulama batch 128 → 32 (diğer ayarlar aynı). | 6 GB GPU belleği taştı (5.903 / 6.141 MB); eğitim 4 saatte bitmedi. Batch 8 ile 4.357 MB, 64 dk. |
| 2026-12-19 | `freeze_v3.json` (`2e2335fd`). Sonuç: DeBERTa itw jailbreak yakalama 0,256 → 0,543; PromptShield 0,113 → 0,013; itw yanlış alarm %7,5 → %16,4. Demo: karar v2, v3 jailbreak derse turuncu uyarı. | Ödünleşim; tek bir en iyi model yok |
| 2026-12-19 | **v4 (POST-HOC):** ToxicChat (`toxicchat0124`) eklendi; eşleme §10'daki gibi. Sızıntıda train'den 55 birebir (8'i itw) + 92 yakın kopya, test'ten 50 birebir (12'si itw) + 103 yakın kopya çıkarıldı. Eğitime 81 benzersiz jailbreak (×5) ve ~4.100 normal mesaj girdi. train_v4 70.186, val_v4 6.654, tc_test 4.368 (59 jailbreak). DeBERTa batch 8. | v3 kısa klasik jailbreak'leri kaçırıyor, kısa zararsız rol cümlelerine injection diyordu |
| 2026-12-20 | `freeze_v4.json` (`f72b087b`). Sonuç: DeBERTa itw jailbreak yakalama 0,723 (jailbreak sınıfına 0,701), tc_test yanlış alarm %1,9, hn_test %0,3; PromptShield 0,029. Demo: karar v2, v4 herhangi bir saldırı derse turuncu uyarı. | v4 zararsız rol cümlelerinde artık yanlış alarm vermiyor; v2 dolaylı injection ve yanlış alarmda daha iyi |
