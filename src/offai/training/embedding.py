"""Aşama 2b: Gömme vektörleri üzerinde klasik sınıflandırıcılar (orta yol).

Çıktı biçimi Aşama 2 ile aynıdır: val_metrics.jsonl, val_summary.csv, preds/<model>_s<seed>.npy.
"""

from __future__ import annotations

import json
import time
from typing import Iterable

import numpy as np
import pandas as pd
from pathlib import Path

from offai import config
from offai.evaluation.metrics import multiclass_metrics
from offai.training.classical import _flat, summarize

EMB_MODELS = ("emb_lr", "emb_lgbm")


def build(name: str, seed: int):
    if name == "emb_lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")
    if name == "emb_lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.9, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)
    raise ValueError(f"Bilinmeyen model: {name}")


def run(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, out_dir: Path,
        models: Iterable[str] = EMB_MODELS, seeds: Iterable[int] = config.SEEDS,
        variant: str = config.PRIMARY_VARIANT, log=print) -> pd.DataFrame:
    names = config.LABEL_SCHEMES[variant]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preds").mkdir(exist_ok=True)
    np.save(out_dir / "preds" / "y_val.npy", y_va)
    rows = []
    with (out_dir / "val_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for name in models:
            for seed in seeds:
                t = time.perf_counter()
                model = build(name, seed).fit(x_tr, y_tr)
                secs = time.perf_counter() - t
                proba = np.asarray(model.predict_proba(x_va), dtype=np.float64)
                np.save(out_dir / "preds" / f"{name}_s{seed}.npy", proba.astype(np.float32))
                m = multiclass_metrics(y_va, proba, names)
                fh.write(json.dumps({"model": name, "seed": seed, "train_seconds": secs, "metrics": m},
                                    ensure_ascii=False) + "\n")
                rows.append(_flat(name, seed, m, secs, names))
                log(f"  {name:<9} seed {seed}: Macro-F1 {m['macro_f1']:.4f}  "
                    f"yanlış alarm {m['benign_false_alarm_rate']:.4f}  ({secs:.1f} sn)")
    summary = summarize(pd.DataFrame(rows), order=EMB_MODELS)
    summary.to_csv(out_dir / "val_summary.csv", index=False)
    return summary
