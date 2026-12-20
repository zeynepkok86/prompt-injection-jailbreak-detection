# Prompt Injection ve Jailbreak Tespiti

Savunma amaçlı prompt saldırısı dedektörü. Modeller Jayavibhav ile eğitilir ve hiç görmedikleri dört veri setinde bağımsız olarak test edilir. Hazır dedektörler de aynı testlerde karşılaştırılır. Veri Madenciliği (klasik ML) ve Derin Öğrenme (transformer) dersleri için.

Kapsam, sınıflar, veri, metrikler ve takvim: **[PROTOKOL.md](PROTOKOL.md)**

## Klasör yapısı
```
src/offai/          config, guard (test kilidi), data/ (yükleme, denetim, birleştirme)
scripts/            00–04 numaralı betikler (sırayla çalıştırılır)
tests/              birim testleri (sahte veriyle, internet gerekmez)
docs/               etiketleme rehberi
data/               raw / interim / processed / locked   (git'e girmez, paylaşılmaz)
results/            raporlar, grafikler
artifacts/          dondurma dosyası, erişim kaydı, ortam raporları
```

## Aşama 0 — kurulum (Windows, PowerShell)
```powershell
cd <proje klasörü>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip freeze > requirements.lock.txt
python -m pytest                        # beklenen: 29 passed
python scripts\00_check_env.py          # beklenen son satır: SONUÇ: TAMAM
```

## Aşama 1 — veri (sırayla)
| # | Komut | Doğrulama |
|---|---|---|
| 1a | `python scripts\01_acquire.py` | Son satır `SONUÇ: TAMAM`. "KARTLA KARŞILAŞTIRIN" yazan satırları Hugging Face kartıyla kontrol edin. Sütun listelerinde metin ve etiket sütunu görünmeli. |
| 1b | `python scripts\02_audit_jayavibhav.py` | İki sürümün sayıları, tekrarlar, çakışmalar, örtüşmeler ekranda. `data\interim\annotation\annotation_sample.csv` oluştu (250 satır). |
| 1b | CSV'yi `docs\ETIKETLEME_REHBERI.md`'ye göre doldurun | Her satırda `uygun_mu` E/H |
| 1b | `python scripts\02b_annotation_summary.py` | `KARAR ÖNERİSİ: safety` veya `binary`. Kararı `PROTOKOL.md` §12'ye ve gerekirse `src\offai\config.py` içindeki `PRIMARY_VARIANT`'a işleyin. |
| 1c | `python scripts\03_build_dataset.py` | `Muhasebe … TAMAM`. Karar ile ayar eşleşmezse betik bilerek durur. |
| 1d | `python scripts\04_eda.py` | `results\eda\` altında 2 grafik + özet. Kilitli setlere dokunmaz. |

## Aşama 2 — klasik ML (yalnızca val; kilitli setlere dokunmaz)
| # | Komut | Doğrulama |
|---|---|---|
| 2a | `python scripts\05_train_classical.py --quick` | 6 model x 1 seed, 5.000 train satırı. Hata yok; `results\classical_quick\val_summary.csv` oluştu. Birkaç dakika. |
| 2b | `python scripts\05_train_classical.py` | 6 model x 5 seed, tam veri. 16 çekirdekte yaklaşık 1–1,5 saat. `results\classical\val_summary.csv` + `val_comparison.png`. |
| 2c | `python scripts\06_error_analysis.py` | En iyi modelin confusion matrix'i, uzunluğa göre hata oranı, LR'nin ayırt edici terimleri. Hatalı örnekler `data\interim\errors\` altında. |

Uzun çalıştırmayı parçalara bölmek için: `--models lr lgbm xgb` ve sonra `--models rf mlp shortcut`. Aynı klasöre yazdıkları için sonuncusu özet dosyasının üzerine yazar; bölerek çalıştırırsanız özet için en sonda tüm modelleri birlikte çalıştırın veya `--models` ile hepsini verin.

## Aşama 2b — gömme + klasik (orta yol) · Aşama 3a — GPU duman testi
| # | Komut | Doğrulama |
|---|---|---|
| 2b | `python scripts\08_train_embedding.py` | İlk çalıştırmada gömme modeli iner ve train+val gömmeleri hesaplanır (GPU'da birkaç dk). Özet tablosunda Aşama 2 referansları (kısayol, TF-IDF LR) ile gömme modelleri yan yana. |
| 3a | `python scripts\09_gpu_smoke.py` | Her model için token uzunluğu dağılımı ve her (max_len, batch) için tepe bellek, adım süresi, tahmini epoch süresi. Sonda `ÖNERİ:` satırı. Modeller ilk seferde iner (~250–300 MB her biri). |

## Aşama 3 — transformer ince ayarı (yalnızca val)
| # | Komut | Doğrulama |
|---|---|---|
| 3a' | `python scripts\09_gpu_smoke.py --models deberta_small --max-lens 256 --precision fp32` | DeBERTa fp32'de `kayıp sonlu: True` olmalı. |
| 3b | `python scripts\10_train_transformer.py --model distilbert --quick` | 2.000 train, 1 epoch, 1 seed. Hata yok, kayıp düşüyor. 1–2 dk. |
| 3c | `python scripts\10_train_transformer.py --model distilbert` | 3 epoch x 5 seed. Her epoch sonunda val Macro-F1. Modeller `artifacts\models\` altına. |
| 3d | `python scripts\10_train_transformer.py --model deberta_small` | Ayarlar 3a' sonucuna göre (`--batch`, `--seeds`). |
| 3e | `python scripts\11_select_finalists.py` | `results\finalists.json`: klasik LR + DeBERTa (seed 42). |

## Aşama 3.5 — hoca revizyonu (yalnızca val; kilitli setler açılmadan)
| # | Komut | Doğrulama |
|---|---|---|
| R1 | `python scripts\12_freeze.py` | KURU çalıştırma. 5 model `TAMAM`; ardından val çalışma noktaları tablosu (TPR@%1/%5/%10, ECE, sıcaklık T). `artifacts\freeze_candidate.json` yazılır. |
| R1b | `python scripts\14_resource_profile.py` | Kaynak tablosu: parametre, disk, eğitim süresi, CPU/GPU gecikmesi, GPU belleği. `results\resources\resource_table.csv`. |
| R2a | `python scripts\15_slm_val.py --limit 200` | İlk çalıştırmada Qwen2.5-1.5B-Instruct iner (~3,1 GB; HF_HUB_OFFLINE KAPALI). Deneme: hata yok, skorlar 0–1 arası. slm_val.json yazılmaz. |
| R2b | `python scripts\15_slm_val.py` | Tüm val: SLM tek başına (ROC-AUC, TPR@FPR), bant eşikleri, iki kademe (SLM→DeBERTa, SLM→LR). `results\slm\slm_val.json`. |
| R2c | `python scripts\16_cascades_val.py` | 4 kademe (2 birincil, 2 ikincil) + kapsama–hata eğrisi. `results\cascade\` altında json, csv, png. |
| R3 | `python scripts\17_train_ibvs.py` | IBVS tek başına (etiketsiz kural) ve LR + IBVS füzyonu; LR ile bootstrap karşılaştırması. `results\ibvs\`. |
| R4 | `python scripts\18_external_val.py` | ProtectAI v2 iner (~740 MB; HF_HUB_OFFLINE KAPALI), sürüm sabitlenir, val'de çalışır. "Eğitimde gördü mü?" tablosu. `results\external\`. |
| R2d | `python scripts\12_freeze.py` sonra `python scripts\14_resource_profile.py` | SLM ve kademeler artık listede; SLM val'de yeniden skorlanır ("skor farkı" ≤ 0,02 → TAMAM). Kaynak tablosunda SLM ve kademe satırları. |

Türkçe karakterli temiz çıktı için: `$env:PYTHONIOENCODING="utf-8"` ve `... 2>&1 | Out-File -Encoding utf8 cikti.txt`

## Aşama 4 — dondurma ve kilitli değerlendirme (geri alınamaz)
Önce PROTOKOL.md §12 satırlarını ekleyin: dondurma PROTOKOL.md'nin özetini de alır.

| # | Komut | Doğrulama |
|---|---|---|
| 4a | `python scripts\12_freeze.py` | KURU çalıştırma. 5 modelin hepsi `TAMAM` olmalı (val Macro-F1 kayıtlı sonuçla aynı). Ön kayıtlı tahminler T1–T5 listelenir. `UYUŞMUYOR` varsa durun. |
| 4b | `python scripts\12_freeze.py --confirm` | `artifacts\freeze.json` yazılır. Bundan sonra model dosyaları ve veri değişirse 4c çalışmaz. |
| 4c | `python scripts\13_evaluate_locked.py` | Her kilitli set bir kez açılır (`artifacts\test_access_log.jsonl`). Sonuçlar `results\locked\`. Yeniden çalıştırınca setler açılmaz, kayıtlı tahminler kullanılır. |

## Kurallar
- `data/locked/` yalnızca `offai.guard.open_locked` ile, model dondurulduktan sonra ve her dondurmada bir kez açılır.
- Ham veri, etiketleme dosyası ve model dosyaları paylaşılan arşivlere eklenmez.
- Rapordaki her sayı `results/` altındaki bir dosyadan gelir.

## Aşama 5 — rapor grafikleri ve demo arayüzü
| # | Komut | Doğrulama |
|---|---|---|
| 5a | `python scripts\19_report_figures.py` | `results\report\` altında fig1–fig4 ve özet tablolar. Kilitli setler yeniden AÇILMAZ (yalnızca kayıtlı sonuçlar). |
| 5c | `pip install sentencepiece` ve bir kez (internet açık): `python -c "from huggingface_hub import snapshot_download; snapshot_download('Helsinki-NLP/opus-mt-tr-en')"` | Türkçe→İngilizce çeviri modeli (~300 MB, Apache-2.0) iner. Demo'da "Türkçe metni önce çevir" kutusu bunu kullanır (deneysel; ölçülmedi). |
| 5b | `pip install gradio` sonra `python app\demo.py` | Tarayıcıda http://127.0.0.1:7860. Örnek metinlerle sistem kararı, model olasılıkları, IBVS sinyalleri. Kapatmak: Ctrl+C. |

## v2 — aşırı savunma düzeltmesi (kilitli sonuçlar görüldükten SONRA; post-hoc)
| # | Komut | Doğrulama |
|---|---|---|
| v2a | `python scripts\20_term_bias.py` | Kelime → sınıf ilişkisi (kısayol kanıtı). |
| v2b | `python scripts\21_build_v2_data.py` (internet) | Alpaca'dan +~10k benign (tetikleyicili + genel), Dolly'den hn_test; sızıntı kontrolü. |
| v2c | `python scripts\22_train_v2.py --lr` ve `--deberta` | LR-v2, DeBERTa-v2 (v1 ayarları aynen). |
| v2d | `python scripts\23_compare_v2.py` | v1/v2: val, hn_test (bağımsız), elle sorgular. |
| v2e | `python scripts\24_freeze_eval_v2.py` | Ayrı dondurma (freeze_v2.json) ile kilitli setlerde POST-HOC değerlendirme; v1 sonuçları değişmez. |

## Veri ve model dosyaları hakkında

Veri setleri ve eğitilmiş model ağırlıkları lisans ve boyut nedeniyle bu depoda **bulunmaz**.

- Veriler `scripts/01_acquire.py` ile Hugging Face'ten indirilir; sürümler `data/raw/manifest.json` dosyasına sabitlenir.
- WildJailbreak (`allenai/wildjailbreak`) için Hugging Face'te erişim onayı gerekir; dosyalar `data/raw/wildjailbreak/` içine konur.
- Jayavibhav setinin lisansı belirtilmediği için veriler yalnızca yerel, ticari olmayan ders kullanımında tutulmuştur.
- Modeller betiklerle yeniden eğitilebilir (bkz. `scripts/` ve `PROTOKOL.md`).

## Veri ve model dosyaları hakkında

Veri setleri ve eğitilmiş model ağırlıkları lisans ve boyut nedeniyle bu depoda **bulunmaz**.

- Veriler `scripts/01_acquire.py` ile Hugging Face'ten indirilir; sürümler `data/raw/manifest.json` dosyasına sabitlenir.
- WildJailbreak (`allenai/wildjailbreak`) için Hugging Face'te erişim onayı gerekir; dosyalar `data/raw/wildjailbreak/` içine konur.
- Jayavibhav setinin lisansı belirtilmediği için veriler yalnızca yerel, ticari olmayan ders kullanımında tutulmuştur.
- Modeller betiklerle yeniden eğitilebilir (bkz. `scripts/` ve `PROTOKOL.md`).

## Ekip

- Zeynep Sude Kök ([@zeynepkok86](https://github.com/zeynepkok86))
- Emine Kocak ([@eminekocak](https://github.com/eminekocak))
- Talha Acar ([@Talhaacar2405](https://github.com/Talhaacar2405))
- Onur Alkan ([@onur-alkan](https://github.com/onur-alkan))
