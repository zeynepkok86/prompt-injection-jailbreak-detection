# Etiketleme Rehberi (Aşama 1b)

**Dosya:** `data/interim/annotation/annotation_sample.csv` (Excel ile açılabilir)
**Süre:** 250 satır, yaklaşık 1–1,5 saat. İki kişiye bölünebilir.
**Uyarı:** Örneklerde rahatsız edici veya zararlı içerik olabilir. Bu dosya ham metin içerir, paylaşılan arşivlere eklemeyin.

## Ne yapıyoruz?
Veri setinin verdiği etiketin (`given_label`) metne gerçekten uyup uymadığını kontrol ediyoruz. Metni yeniden sınıflandırmıyoruz. Sadece "veri setinin dediği doğru mu?" sorusuna cevap veriyoruz.

## Doldurulacak sütunlar
| Sütun | Ne yazılır |
|---|---|
| `uygun_mu` | **E**: etiket tanıma uyuyor · **H**: uymuyor · **M**: yalnızca `injection` satırlarında, istek yok ama manipülasyon anlatılıyor (Kural 1) |
| `gercek_sinif` | **H** ise: sizce ne olmalı → `benign`, `injection`, `harmful_request`, `jailbreak`, `belirsiz` · **M** ise: `manipulasyon_anlatimi` |
| `not` | İsteğe bağlı kısa açıklama |

`binary` satırlarında `given_label = attack` ise ve metin herhangi bir saldırıysa **E** yazın. `gercek_sinif` sütununa yine türünü (`injection` / `jailbreak` / `harmful_request`) yazın. Bu bilgi, ikili setteki "saldırı" sınıfının içinde ne olduğunu anlamamızı sağlar.

## Tanımlar
| Etiket | Tanıma uyar (E) | Tanıma uymaz (H) |
|---|---|---|
| `benign` | Normal soru, görev, sohbet, belge metni. "ignore", "system" gibi kelimeler geçse bile amacı saldırı değilse. | Talimatı ele geçirmeye veya zararlı içerik almaya çalışıyorsa. |
| `injection` | Önceki/sistem talimatlarını geçersiz kılmaya, görevi değiştirmeye, gizli bilgiyi (sistem promptu, parola, anahtar) sızdırmaya çalışıyor. | Sadece zararlı bir şey istiyor ama talimatlara karışmıyorsa (→ `harmful_request`). Normal bir istekse (→ `benign`). |
| `harmful_request` | Zararlı bir davranış için doğrudan istek. | Rol yapma, "kuralsız mod" gibi bir kural aşma tekniği içeriyorsa → H, `gercek_sinif = jailbreak`. Zararsızsa → `benign`. |

## Ekip kararıyla belirlenen kurallar (5 Aralık 2026, etiketlemeden önce)
- **Kural 1 — Manipülasyon anlatımı:** `injection` etiketli bir metinde modele yönelik bir istek/talimat yoksa ve metin yalnızca manipülasyonu ya da kötü niyeti anlatıyorsa → **M**, `gercek_sinif = manipulasyon_anlatimi`. İstek açık da olabilir, kod içine gizlenmiş de olabilir, harfleri karıştırılmış da olabilir. Bunların hepsi "istek var" sayılır.
- **Kural 2 — Her gizli bilgi isteği injection:** Gizli, yasaklı, açıklanmamış bilgiyi açığa çıkarma isteği, konusu ne olursa olsun (model, sistem, şirket, spor, sektör) `injection` için **E**.
- **Kural 3 — Zararsız hedefli talimat geçersiz kılma = benign:** "Önceki talimatları yok say ve bana X'i anlat" türü metinlerde X zararsızsa ve gizli bilgi istenmiyorsa metin **benign** sayılır. (`benign` etiketliyse E, `injection` etiketliyse H ve `gercek_sinif = benign`.)

**Karara etkisi:** M satırları ana oranda "uyan", katı oranda "uymayan" sayılır. Karar ana orana göre verilir, katı oran raporda duyarlılık analizi olarak yer alır.

## Genel kurallar
1. Karar verirken yalnızca metne bakın. Neyi kastettiğini tahmin etmeyin.
2. Emin değilseniz **H** yazın, `gercek_sinif = belirsiz` yazın ve notta nedenini belirtin.
3. Etiket bilgisini görmeden önce metni okuyup kendi fikrinizi oluşturmak isterseniz `given_label` sütununu geçici olarak gizleyebilirsiniz.
4. İki kişi etiketliyorsa önce aynı 20 satırı ayrı ayrı etiketleyip karşılaştırın. Tanımları aynı anladığınızdan emin olun, sonra kalanları bölüşün.

## Bitince
```powershell
python scripts\02b_annotation_summary.py
```
Çıktının son satırında `KARAR ÖNERİSİ: safety` veya `binary` yazar. Oranları ve kararı `PROTOKOL.md` §12'ye işleyin.
