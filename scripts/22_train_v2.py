"""v2 modellerinin eğitimi: aynı ayarlar, yalnızca eğitim verisi train_v2 (genel zor negatiflerle).

  python scripts/22_train_v2.py --lr          # LR-v2 (dakikalar)
  python scripts/22_train_v2.py --deberta     # DeBERTa-v2, seed 42, 3 epoch (~40 dk, GPU)
Val aynıdır; model seçimi/ayar YAPILMAZ (v1 ayarları aynen). Çıktı: artifacts/models/v2/, results/v2/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402
from offai.features.text_features import fit_tfidf  # noqa: E402
from offai.models import classical as cm  # noqa: E402
from offai.training.transformer import PRESETS, TrainConfig, run  # noqa: E402

SEED = 42


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", action="store_true")
    ap.add_argument("--deberta", action="store_true")
    args = ap.parse_args()
    if not (args.lr or args.deberta):
        sys.exit("--lr ve/veya --deberta verin.")
    train, val = load_split("train_v2"), load_split("val")
    y_tr, y_va = train["label"].to_numpy(int), val["label"].to_numpy(int)
    mdir = config.ARTIFACTS / "models" / "v2"
    out = config.RESULTS / "v2"
    mdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train_v2: {len(train)} satır | sınıflar {train['label'].value_counts().sort_index().to_dict()}")

    if args.lr:
        t0 = time.perf_counter()
        vec, x = fit_tfidf(train["text"])
        lr = cm.fit("lr", cm.build("lr", SEED), x, y_tr)
        secs = time.perf_counter() - t0
        joblib.dump({"vectorizer": vec, "model": lr}, mdir / "lr_tfidf_v2.joblib")
        p = lr.predict_proba(vec.transform(val["text"]))
        np.save(out / "lr_v2_val.npy", p.astype(np.float32))
        m = multiclass_metrics(y_va, p, config.labels())
        (out / "lr_v2_val.json").write_text(json.dumps({"train_seconds": secs, "metrics": m}, indent=2,
                                                       default=float), encoding="utf-8")
        print(f"LR-v2: val Macro-F1 {m['macro_f1']:.4f} | yanlış alarm {m['benign_false_alarm_rate']:.2%} | "
              f"saldırı yakalama {m['attack_recall']:.2%} | {secs:.0f} sn")

    if args.deberta:
        cfg = TrainConfig(key="deberta_small_v2", **PRESETS["deberta_small"])
        print(f"DeBERTa-v2 eğitiliyor: {cfg}")
        summary = run(cfg, train, val, out / "transformer", seeds=[SEED], models_dir=mdir)
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
