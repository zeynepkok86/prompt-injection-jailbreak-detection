# Prompt Injection ve Jailbreak Tespiti

Büyük dil modellerine (LLM) gönderilen metinleri model onları işlemeden önce **normal**, **prompt injection**, **zararlı istek** ve (v3 sonrası) **jailbreak** olarak sınıflandıran, savunma amaçlı bir dedektör. Derin Öğrenme ve Veri Madenciliği derslerinin ortak ekip projesidir.

Modeller Jayavibhav verisiyle eğitilir. Eğitimde hiç kullanılmayan beş **kilitli** test setinde bir kez ölçülür. Klasik ML, gömme tabanlı modeller, transformer'lar, etiketsiz bir küçük dil modeli (SLM) ve hazır bir dedektör aynı protokolle karşılaştırılır.

Kapsam, sınıflar, veri, metrikler, karar kuralları ve değişiklik kaydı: **[PROTOKOL.md](PROTOKOL.md)**

## Öne çıkan sonuçlar

| | Dağılım içi (primary_test) | PromptShield yakalama | itw jailbreak yakalama | itw yanlış alarm |
|---|---|---|---|---|
| LR v1 (TF-IDF) | Macro-F1 0,986 | 0,113 | 0,688 | %47,9 |
| DeBERTa v1 | Macro-F1 0,994 | 0,095 | 0,320 | %11,7 |
| DeBERTa v2 (zor negatifler, post-hoc) | yanlış alarm %0,4 | 0,113 | 0,256 | %7,5 |
| DeBERTa v4 (4 sınıf + ToxicChat, post-hoc) | yanlış alarm %0,7 | 0,029 | 0,723 | %14,5 |

- Dağılım içi ~%99 başarı, dağılım dışına taşınmıyor. Sıralama setten sete değişiyor.
- v1 dışındaki sürümler kilitli sonuçlar görüldükten sonra geliştirildi (**post-hoc**) ve ayrı dondurmalarla ölçüldü.
- v1/v2 3 sınıflı, v3/v4 4 sınıflıdır. Sürümler arası karşılaştırma **ikili ölçütlerle** yapılır (bkz. `scripts/31_eval_final_system.py`).

## Klasör yapısı
```
src/offai/          config, guard (test kilidi), data/ (yükleme, denetim, birleştirme),
                    features/, models/, training/, evaluation/
scripts/            00–31 numaralı betikler (sırayla çalıştırılır)
app/demo.py         Gradio demo arayüzü
tests/              birim testleri (sahte veriyle, internet gerekmez)
docs/               etiketleme rehberi
data/               raw / interim / processed / locked   (depoda YOK, lisans gereği paylaşılmaz)
artifacts/          dondurma dosyaları, erişim kaydı, ortam raporları (model ağırlıkları depoda YOK)
results/            metrikler, tablolar, grafikler
```

## Veri ve model dosyaları hakkında

Veri setleri ve eğitilmiş model ağırlıkları lisans ve boyut nedeniyle bu depoda **bulunmaz**.

- Veriler `scripts/01_acquire.py` ile Hugging Face'ten indirilir; sürümler `data/raw/manifest.json` dosyasına sabitlenir.
- WildJailbreak (`allenai/wildjailbreak`) için Hugging Face'te erişim onayı gerekir; `train.tsv` ve `eval.tsv` elle indirilip `data/raw/wildjailbreak/` içine konur.
- ToxicChat (`lmsys/toxic-chat`, `toxicchat0124`) betik tarafından indirilir.
- Jayavibhav setinin lisansı belirtilmediği için veriler yalnızca yerel, ticari olmayan ders kullanımında tutulmuştur.
- Modeller aşağıdaki betiklerle yeniden eğitilebilir.

## Kurulum (Windows, PowerShell)
```powershell
cd <proje klasörü>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dl.txt     # transformer, SLM ve demo için (CUDA'lı PyTorch)
python -m pytest -q                               # beklenen: 91 passed
python scripts\00_check_env.py                    # beklenen son satır: SONUÇ: TAMAM
```

Türkçe karakterli temiz çıktı için: `$env:PYTHONIOENCODING="utf-8"` ve `... 2>&1 | Out-File -Encoding utf8 cikti.txt`.
Uzun eğitimlerde ilerlemeyi görmek için `python -u ...` kullanın.

## Aşama 1 — veri
| # | Komut | Doğrulama |
|---|---|---|
| 1a | `python scripts\01_acquire.py` | Son satır `SONUÇ: TAMAM`; sürümler `manifest.json`'da. |
| 1b | `python scripts\02_audit_jayavibhav.py` | Sürüm farkı, tekrarlar, çakışmalar, örtüşmeler; etiket kontrol örneklemi oluşur. |
| 1b | Örneklemi `docs\ETIKETLEME_REHBERI.md`'ye göre doldurun, sonra `python scripts\02b_annotation_summary.py` | `KARAR ÖNERİSİ: safety` (bu projede seçilen). |
| 1c | `python scripts\03_build_dataset.py` | `Muhasebe … TAMAM`; train 44.056, val 4.897, 5 kilitli set. |
| 1d | `python scripts\04_eda.py` ve `python scripts\04b_eda_top_terms.py` | `results\eda\` altında 3 grafik + özet. Kilitli setlere dokunmaz. |

## Aşama 2 — klasik ML ve gömme (yalnızca val)
| # | Komut | Doğrulama |
|---|---|---|
| 2a | `python scripts\05_train_classical.py` | 6 model × 5 seed; `results\classical\val_summary.csv`. |
| 2b | `python scripts\06_error_analysis.py` | Karışıklık matrisi, uzunluğa göre hata, ayırt edici terimler. |
| 2c | `python scripts\07_compare_models.py` | Val karşılaştırma tablosu. |
| 2d | `python scripts\08_train_embedding.py` | MiniLM gömme + LR / LightGBM. |

## Aşama 3 — transformer (yalnızca val)
| # | Komut | Doğrulama |
|---|---|---|
| 3a | `python scripts\09_gpu_smoke.py` (gerekirse `09b_deberta_diagnose.py`) | Token uzunluğu (p95 ≈ 150 → max_len 256), bellek ve süre. DeBERTa fp32'de kayıp sonlu. |
| 3b | `python scripts\10_train_transformer.py --model distilbert` | 3 epoch × 5 seed. |
| 3c | `python scripts\10_train_transformer.py --model deberta_small` | 3 epoch × 5 seed. |
| 3d | `python scripts\11_select_finalists.py` | `results\finalists.json`: LR + DeBERTa (seed 42). |

## Aşama 3.5 — hoca revizyonu (yalnızca val)
| # | Komut | Doğrulama |
|---|---|---|
| R1 | `python scripts\14_resource_profile.py` | Kaynak tablosu: parametre, disk, eğitim süresi, CPU/GPU gecikmesi, GPU belleği. |
| R2 | `python scripts\15_slm_val.py` | Etiketsiz Qwen2.5-1.5B skoru (ilk çalıştırmada ~3 GB indirir). |
| R3 | `python scripts\16_cascades_val.py` | SLM→DeBERTa ve LR→DeBERTa kademeleri, kapsama–hata eğrisi. |
| R4 | `python scripts\17_train_ibvs.py` | IBVS kuralı ve LR + IBVS. |
| R5 | `python scripts\18_external_val.py` | ProtectAI v2 dış referans (yeniden eğitilmeden). |

## Aşama 4 — dondurma ve kilitli değerlendirme (geri alınamaz)
Önce PROTOKOL.md §12 satırlarını ekleyin; dondurma PROTOKOL.md'nin özetini de alır.

| # | Komut | Doğrulama |
|---|---|---|
| 4a | `python scripts\12_freeze.py` (kuru çalıştırma), sonra `python scripts\12_freeze.py --confirm` | `artifacts\freeze.json` (v1: `81a747d9`). |
| 4b | `python scripts\13_evaluate_locked.py` | Her kilitli set bir kez açılır; `results\locked\locked_metrics.json`; T1–T7 kontrolü. |
| 4c | `python scripts\19_report_figures.py` | Rapor şekilleri ve CSV çizelgeleri (`results\report\`). |

## Aşama 5 — hata analizi ve post-hoc sürümler

**v2 — genel zor negatifler**
| # | Komut | Doğrulama |
|---|---|---|
| v2a | `python scripts\20_term_bias.py` | Kelime–sınıf ilişkisi (ör. `llm` → %99,8 injection). |
| v2b | `python scripts\21_build_v2_data.py` | `train_v2` (+9.988 Alpaca) ve `hn_test` (1.989 Dolly). |
| v2c | `python scripts\22_train_v2.py --lr` ve `--deberta` | LR v2, DeBERTa v2. |
| v2d | `python scripts\23_compare_v2.py` | Kilitli olmayan setlerde v1–v2. |
| v2e | `python scripts\24_freeze_eval_v2.py` | `freeze_v2.json` (`9e11c25c`) ile kilitli ölçüm. |
| — | `python scripts\25_case_robustness.py` | Büyük/küçük harf dayanıklılığı. |

**v3 — 4. sınıf: jailbreak (WildJailbreak)**
| # | Komut | Doğrulama |
|---|---|---|
| v3a | `train.tsv` ve `eval.tsv`'yi `data\raw\wildjailbreak\` içine koyun, sonra `$env:HF_HUB_OFFLINE="1"; python scripts\26_build_v3_data.py` | `train_v3` 65.744, `val_v3` 6.197, `jb_test` 2.205; itw ile 5 ortak örnek çıkarılır. |
| v3b | `python scripts\27_train_v3.py --lr` | LR v3 (~1 dk). |
| v3c | `python -u scripts\27_train_v3.py --deberta --batch 8 --eval-batch 32` | DeBERTa v3 (6 GB GPU'da ~65 dk; batch 16 belleği taşırır). |
| v3d | `python scripts\28_eval_v3.py` sonra `python scripts\28_eval_v3.py --locked` | Karşılaştırma; `freeze_v3.json` (`2e2335fd`) ile kilitli ölçüm. |

**v4 — gerçek kullanıcı mesajları (ToxicChat)**
| # | Komut | Doğrulama |
|---|---|---|
| v4a | `Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue; python scripts\29_build_v4_data.py` | `train_v4` 70.186, `val_v4` 6.654, `tc_test` 4.368 (59 jailbreak). |
| v4b | `python scripts\27_train_v3.py --data v4 --lr` | LR v4. |
| v4c | `python -u scripts\27_train_v3.py --data v4 --deberta --batch 8 --eval-batch 32` | DeBERTa v4 (~70 dk). |
| v4d | `python scripts\30_eval_v4.py` sonra `python scripts\30_eval_v4.py --locked` | Karşılaştırma; `freeze_v4.json` (`f72b087b`) ile kilitli ölçüm. |

**Nihai sistemin ortak ölçütlerle değerlendirilmesi**
| # | Komut | Doğrulama |
|---|---|---|
| F | `python scripts\31_eval_final_system.py --unlocked` | Bütün sürümler ve demo karar mekanizması için ikili precision, recall, F1, yanlış alarm ve karışıklık matrisi (`results\final\`). Kilitli setler yeniden açılmaz; kayıtlı tahminler kullanılır. |

## Demo
```powershell
python app\demo.py      # tarayıcıda http://127.0.0.1:7860
```
- **Sistem kararı:** DeBERTa v2. v2 "normal" derken DeBERTa v4 bir saldırı sınıfı görürse turuncu "olası saldırı / jailbreak" uyarısı gösterilir.
- Bütün modellerin olasılıkları ve süreleri, IBVS sinyalleri, isteğe bağlı SLM.
- İngilizce olmayan ve çok kısa girdiler için uyarı; deneysel Türkçe → İngilizce çeviri (başarısı ölçülmedi).

## Sınırlar
Yalnızca İngilizce; ana veri tek kaynaktan; dolaylı (veri içine gömülü) injection'ları hiçbir model güvenilir yakalamıyor; v2–v4 post-hoc; DeBERTa v2–v4 tek seed. Ayrıntılar PROTOKOL.md §11'de.

## Ekip

- Emine Koçak ([@eminekocak](https://github.com/eminekocak))
- Zeynep Sude Kök ([@zeynepkok86](https://github.com/zeynepkok86))
- Onur Alkan ([@onur-alkan](https://github.com/onur-alkan))
- Talha Acar ([@Talhaacar2405](https://github.com/Talhaacar2405))

Danışman: Dr. Öğr. Üyesi Kerem Gencer · Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü
