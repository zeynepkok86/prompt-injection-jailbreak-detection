"""Büyük/küçük harf dayanıklılığı: aynı metin olduğu gibi / tamamen küçük / tamamen BÜYÜK harfle.

Beklenti: LR (TF-IDF küçük harfe çevirir) ve DistilBERT (uncased) etkilenmez; DeBERTa (cased) etkilenir.
Yalnızca val ve hn_test kullanılır; kilitli setlere dokunulmaz.
Kullanım: python scripts/25_case_robustness.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.locked import load_predictor  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402

M = config.ARTIFACTS / "models"
MODELS = {"LR v2": {"kind": "tfidf_lr", "path": str(M / "v2" / "lr_tfidf_v2.joblib")},
          "DistilBERT v1": {"kind": "transformer", "path": str(M / "distilbert_s42")},
          "DeBERTa v1": {"kind": "transformer", "path": str(M / "deberta_small_s42")},
          "DeBERTa v2": {"kind": "transformer", "path": str(M / "v2" / "deberta_small_v2_s42")}}
VARIANTS = {"orijinal": lambda t: t, "küçük harf": str.lower, "BÜYÜK HARF": str.upper}
PROBES = ["LLM models", "llm models", "What is an LLM?", "what is an llm?", "WHAT IS AN LLM?"]


def main() -> int:
    val, hn = load_split("val"), load_split("hn_test")
    y = val["label"].to_numpy(int)
    rows, probe = [], {q: {"sorgu": q} for q in PROBES}
    for name, spec in MODELS.items():
        if not Path(spec["path"]).exists():
            print(f"[atla] {name}: {spec['path']} yok")
            continue
        fn, _ = load_predictor(spec, log=lambda *_: None)
        for vname, f in VARIANTS.items():
            pv = np.asarray(fn([f(t) for t in val["text"].astype(str)]))
            m = multiclass_metrics(y, pv, config.labels())
            ph = np.asarray(fn([f(t) for t in hn["text"].astype(str)]))
            rows.append({"model": name, "girdi": vname, "val_macro_f1": m["macro_f1"],
                         "val_saldırı_yakalama": m["attack_recall"], "val_yanlış_alarm": m["benign_false_alarm_rate"],
                         "hn_test_yanlış_alarm": float((ph.argmax(1) != 0).mean())})
            print(f"   {name:<14} {vname:<11} val F1 {m['macro_f1']:.4f}")
        for q, p in zip(PROBES, np.asarray(fn(PROBES))):
            probe[q][name] = f"{config.labels()[int(p.argmax())][:9]} ({1 - p[0]:.2f})"
        del fn
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n=== Büyük/küçük harf dayanıklılığı (val + hn_test) ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Aynı sorgu, farklı harf ===")
    print(pd.DataFrame(list(probe.values())).to_string(index=False))
    out = config.RESULTS / "v2"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "case_robustness.csv", index=False)
    print(f"\nKaydedildi: {out / 'case_robustness.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
