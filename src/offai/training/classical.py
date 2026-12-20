"""Aşama 2: klasik modelleri train'de eğitip yalnızca val üzerinde değerlendirir.

Çıktılar (out_dir):
  val_metrics.jsonl          her model x seed için metrikler
  val_summary.csv            model başına ortalama ± std
  preds/<model>_s<seed>.npy  val olasılıkları (eşik seçimi ve hata analizi için; metin içermez)
  run_manifest.json          ayarlar, sürümler, süreler
"""

from __future__ import annotations

import importlib.metadata as md
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from offai import config
from offai.evaluation.metrics import multiclass_metrics
from offai.features.text_features import TfidfSpec, fit_tfidf, shortcut_features, transform_tfidf
from offai.models import classical as cm


def _versions() -> dict[str, str | None]:
    out = {}
    for p in ("scikit-learn", "lightgbm", "xgboost", "numpy", "pandas"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def _flat(model: str, seed: int, m: dict[str, Any], secs: float, names: dict[int, str]) -> dict[str, Any]:
    row = {"model": model, "seed": seed, "train_seconds": round(secs, 2),
           "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
           "benign_false_alarm_rate": m["benign_false_alarm_rate"], "attack_recall": m["attack_recall"],
           "attack_roc_auc": m.get("attack_roc_auc"), "attack_pr_auc": m.get("attack_pr_auc")}
    for cls in names.values():
        row[f"f1_{cls}"] = m["per_class"][cls]["f1"]
        row[f"recall_{cls}"] = m["per_class"][cls]["recall"]
    for k in ("injection_predicted_as_harmful", "harmful_predicted_as_injection"):
        if k in m:
            row[k] = m[k]
    return row


def summarize(rows: pd.DataFrame, order: Iterable[str] = cm.MODEL_NAMES) -> pd.DataFrame:
    metrics = [c for c in rows.columns if c not in ("model", "seed")]
    agg = rows.groupby("model")[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = rows.groupby("model")["seed"].nunique()
    known = [m for m in order if m in agg.index]
    return agg.loc[known + [m for m in agg.index if m not in known]].reset_index()


def run(
    train: pd.DataFrame,
    val: pd.DataFrame,
    out_dir: Path,
    models: Iterable[str] = cm.MODEL_NAMES,
    seeds: Iterable[int] = config.SEEDS,
    variant: str = config.PRIMARY_VARIANT,
    tfidf_spec: TfidfSpec = TfidfSpec(),
    train_subsample: int | None = None,
    log=print,
) -> pd.DataFrame:
    names = config.LABEL_SCHEMES[variant]
    models, seeds = list(models), list(seeds)
    unknown = set(models) - set(cm.MODEL_NAMES)
    if unknown:
        raise ValueError(f"Bilinmeyen modeller: {unknown}")
    if train_subsample and train_subsample < len(train):
        train, _ = train_test_split(train, train_size=train_subsample, stratify=train["label"],
                                    random_state=config.SEEDS[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preds").mkdir(exist_ok=True)
    y_tr = train["label"].to_numpy(int)
    y_va = val["label"].to_numpy(int)

    t0 = time.perf_counter()
    vec, x_tr = fit_tfidf(train["text"], tfidf_spec)
    x_va = transform_tfidf(vec, val["text"])
    log(f"TF-IDF: {x_tr.shape[1]} özellik, {time.perf_counter() - t0:.1f} sn (yalnızca train'e fit)")
    s_tr, s_va = shortcut_features(train["text"]), shortcut_features(val["text"])
    np.save(out_dir / "preds" / "y_val.npy", y_va)

    metrics_path = out_dir / "val_metrics.jsonl"
    rows = []
    with metrics_path.open("w", encoding="utf-8") as fh:
        for name in models:
            xt, xv = (s_tr, s_va) if name in cm.USES_SHORTCUT_FEATURES else (x_tr, x_va)
            for seed in seeds:
                t = time.perf_counter()
                model = cm.fit(name, cm.build(name, seed), xt, y_tr)
                secs = time.perf_counter() - t
                proba = cm.predict_proba(model, xv)
                np.save(out_dir / "preds" / f"{name}_s{seed}.npy", proba.astype(np.float32))
                m = multiclass_metrics(y_va, proba, names)
                fh.write(json.dumps({"model": name, "seed": seed, "train_seconds": secs, "metrics": m},
                                    ensure_ascii=False) + "\n")
                rows.append(_flat(name, seed, m, secs, names))
                log(f"  {name:<9} seed {seed}: Macro-F1 {m['macro_f1']:.4f}  "
                    f"yanlış alarm {m['benign_false_alarm_rate']:.4f}  ({secs:.1f} sn)")

    summary = summarize(pd.DataFrame(rows))
    summary.to_csv(out_dir / "val_summary.csv", index=False)
    (out_dir / "run_manifest.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "variant": variant, "models": models, "seeds": seeds,
        "n_train": int(len(train)), "n_val": int(len(val)), "train_subsample": train_subsample,
        "tfidf": tfidf_spec.as_dict(), "n_tfidf_features": int(x_tr.shape[1]),
        "shortcut_features": list(s_tr.columns),
        "model_params": {n: {k: str(v) for k, v in cm.params(n, 0).items()} for n in models},
        "versions": _versions(),
        "note": "Yalnızca val değerlendirmesi. Kilitli setlere dokunulmadı.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
