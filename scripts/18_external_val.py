"""R4: Dış referans model (ProtectAI v2) — indirme, sürüm sabitleme, val değerlendirmesi.

Model yeniden EĞİTİLMEZ; olduğu gibi çalıştırılır (makaledeki LLM Guard / ProtectAI referansı gibi).
İlk çalıştırmada model iner (~740 MB): HF_HUB_OFFLINE KAPALI olmalı.
Çıktı: results/external/protectai_v2.json, protectai_v2_val.npy

Kullanım: python scripts/18_external_val.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.operating import FPR_LEVELS, binary_macro_f1, tpr_at_fpr_roc  # noqa: E402
from offai.models.external import PROTECTAI_V2, ExternalClassifier, download  # noqa: E402

# Model kartındaki veri listesine göre (eğitim verisinin tamamı yayımlanmamıştır).
SEEN = {
    "primary_test": "bilinmiyor (Jayavibhav listede yok)",
    "promptshield_test": "bilinmiyor (listede yok)",
    "itw": "muhtemelen kısmen (jackhhao/jailbreak-classification jailbreakchat kaynaklı istemler içerir)",
    "deepset": "bilinmiyor (listede yok; v1 kartında da yok)",
    "notinject": "hayır (NotInject modelden sonra yayımlandı)",
}


def main() -> int:
    from huggingface_hub import HfApi

    rev = None
    for _ in range(3):
        try:
            rev = HfApi().model_info(PROTECTAI_V2).sha
            break
        except Exception:  # noqa: BLE001
            pass
    path = download(PROTECTAI_V2, revision=rev) if rev else download(PROTECTAI_V2, local_only=True)
    rev = rev or Path(path).name
    clf = ExternalClassifier(path)
    print(f"{PROTECTAI_V2} @ {rev[:12]} | {clf.n_params / 1e6:.0f}M parametre | {clf.device} | etiketler "
          f"{clf.labels} -> saldırı sınıfı {clf.attack_index}")

    val = load_split("val")
    y = val["label"].to_numpy(int)
    y_bin = (y != 0).astype(int)
    t0 = time.perf_counter()
    s = clf.score(val["text"].astype(str).tolist())
    secs = time.perf_counter() - t0
    out = config.RESULTS / "external"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "protectai_v2_val.npy", s)

    f1 = binary_macro_f1(y_bin, s >= 0.5)
    print(f"Süre {secs:.0f} sn ({secs / len(s) * 1000:.1f} sn / 1.000) | kesilen metin {clf.last_truncated_share:.1%}")
    print(f"\n=== ProtectAI v2 (yeniden eğitilmeden, val) ===\nROC-AUC {roc_auc_score(y_bin, s):.4f} | "
          + " | ".join(f"TPR@%{f * 100:g} {tpr_at_fpr_roc(y_bin, s, f):.3f}" for f in FPR_LEVELS)
          + f" | ikili Macro-F1 (0,5) {f1:.4f} | yanlış alarm {(s[y_bin == 0] >= 0.5).mean():.2%}")
    for c, name in config.labels().items():
        m = y == c
        print(f"   {name:<16} n={m.sum():>5}  ortalama skor {s[m].mean():.3f}  saldırı payı {(s[m] >= 0.5).mean():.1%}")
    print("\nEğitimde görmüş olabilir mi? (model kartına göre)")
    for k, v in SEEN.items():
        print(f"   {k:<18} {v}")

    (out / "protectai_v2.json").write_text(json.dumps({
        "model": PROTECTAI_V2, "revision": rev, "path": str(path), "labels": clf.labels,
        "attack_index": clf.attack_index, "max_len": clf.max_len, "n_params": clf.n_params,
        "val_binary_f1": f1, "val_seconds": secs, "truncated_share": clf.last_truncated_share,
        "scores": str(out / "protectai_v2_val.npy"), "seen_in_training": SEEN}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nKaydedildi: {out / 'protectai_v2.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
