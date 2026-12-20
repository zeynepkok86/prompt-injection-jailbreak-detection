"""R3: IBVS yapısal sinyalleri (yalnızca val; kilitli setlere dokunmaz).

1. IBVS'yi tek başına, etiketsiz bir kural skoru olarak val'de değerlendirir (ROC-AUC, TPR@FPR, tripwire).
2. Makaledeki 'TF-IDF + IBVS Structured' füzyonunu eğitir: LR'ye 19 yapısal özellik eklenir (lr_ibvs).
3. lr_ibvs ile LR'yi seed 42 tahminlerinde eşleştirilmiş bootstrap ile karşılaştırır.
Çıktı: results/ibvs/ (val_metrics.jsonl, preds/, ibvs_val.json)

Kullanım: python scripts/17_train_ibvs.py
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
from offai.evaluation.compare import macro_f1_from_pred, paired_bootstrap  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402
from offai.evaluation.operating import FPR_LEVELS, binary_macro_f1, tpr_at_fpr_roc  # noqa: E402
from offai.features.ibvs import FEATURE_NAMES, IBVS_VERSION, ibvs_matrix, ibvs_proba, tfidf_ibvs_features  # noqa: E402
from offai.features.text_features import fit_tfidf  # noqa: E402
from offai.models import classical as cm  # noqa: E402

SEED = 42


def main() -> int:
    train, val = load_split("train"), load_split("val")
    y_tr, y = train["label"].to_numpy(int), val["label"].to_numpy(int)
    y_bin = (y != 0).astype(int)
    k = len(config.labels())
    out = config.RESULTS / "ibvs"
    (out / "preds").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    m_val = ibvs_matrix(val["text"])
    print(f"IBVS {IBVS_VERSION}: val özellikleri {m_val.shape} ({time.perf_counter() - t0:.1f} sn)")
    tot, trip = m_val[:, FEATURE_NAMES.index("total")], m_val[:, FEATURE_NAMES.index("tripwire")] > 0

    print("\n=== IBVS tek başına (etiketsiz kural, val) ===")
    p_rule = ibvs_proba(val["text"].tolist())
    s = p_rule[:, 1]
    rule_f1 = binary_macro_f1(y_bin, p_rule.argmax(1) != 0)
    print(f"ROC-AUC {roc_auc_score(y_bin, tot):.4f} | " + " | ".join(
        f"TPR@%{f * 100:g} {tpr_at_fpr_roc(y_bin, tot, f):.3f}" for f in FPR_LEVELS)
        + f" | ikili Macro-F1 (skor>=5) {rule_f1:.4f}")
    for c, name in config.labels().items():
        m = y == c
        print(f"   {name:<16} n={m.sum():>5}  ortalama skor {tot[m].mean():6.2f}  tripwire {trip[m].mean():6.1%}  "
              f"skor>=5 {(tot[m] >= 5).mean():6.1%}")
    act = {n: [(m_val[y == c, i] != 0).mean() for c in config.labels()] for i, n in enumerate(FEATURE_NAMES[:7])}
    print("   bileşen etkinlik oranı (benign / injection / harmful): " +
          "; ".join(f"{n} {a[0]:.0%}/{a[1]:.0%}/{a[2]:.0%}" for n, a in act.items()))
    np.save(out / "preds" / "ibvs_rule_val.npy", p_rule.astype(np.float32))

    print("\n=== LR + IBVS (TF-IDF + 19 yapısal özellik) ===")
    t0 = time.perf_counter()
    vec, _ = fit_tfidf(train["text"])
    x_tr = tfidf_ibvs_features(vec, train["text"].tolist())
    model = cm.fit("lr", cm.build("lr", SEED), x_tr, y_tr)
    secs = time.perf_counter() - t0
    proba = model.predict_proba(tfidf_ibvs_features(vec, val["text"].tolist()))
    met = multiclass_metrics(y, proba, config.labels())
    np.save(out / "preds" / f"lr_ibvs_s{SEED}.npy", proba.astype(np.float32))
    np.save(out / "preds" / "y_val.npy", y)
    with (out / "val_metrics.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"model": "lr_ibvs", "seed": SEED, "train_seconds": secs, "metrics": met}) + "\n")
    lr_p = np.load(config.RESULTS / "classical" / "preds" / f"lr_s{SEED}.npy")
    cmp_ = paired_bootstrap(y, proba.argmax(1), lr_p.argmax(1), k)
    print(f"lr_ibvs val Macro-F1 {met['macro_f1']:.4f} | LR {macro_f1_from_pred(y, lr_p.argmax(1), k):.4f} | "
          f"fark {cmp_['diff']:+.4f} %95 GA [{cmp_['ci95'][0]:+.4f}, {cmp_['ci95'][1]:+.4f}] -> "
          f"{'ayırt edilebilir' if cmp_['distinguishable'] else 'ayırt edilemez'} | yanlış alarm "
          f"{met['benign_false_alarm_rate']:.2%} | eğitim {secs:.0f} sn")
    print("NOT: lr_ibvs finalist seçimine girmez (finalistler Aşama 3'te belirlendi); referans model olarak dondurulur.")

    (out / "ibvs_val.json").write_text(json.dumps({
        "version": IBVS_VERSION, "rule_center": 5.0, "rule_binary_f1": rule_f1,
        "rule_roc_auc": float(roc_auc_score(y_bin, tot)), "lr_ibvs_macro_f1": met["macro_f1"],
        "lr_ibvs_vs_lr": cmp_}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nKaydedildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
