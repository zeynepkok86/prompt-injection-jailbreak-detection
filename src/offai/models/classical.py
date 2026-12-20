"""Klasik modeller (PROTOKOL §8). Hepsi aynı TF-IDF temsilini kullanır; 'shortcut' yalnızca biçim özelliklerini.

Sınıf dengesizliği (zararlı istek ~%6,5): LR, RF, LightGBM sınıf ağırlığıyla; XGBoost örnek ağırlığıyla.
MLPClassifier ağırlık desteklemediği için ağırlıksız eğitilir (raporda belirtilir).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

MODEL_NAMES = ("shortcut", "lr", "lgbm", "xgb", "rf", "mlp")
USES_SHORTCUT_FEATURES = {"shortcut"}


def params(name: str, seed: int) -> dict[str, Any]:
    if name == "lr":
        return {"C": 4.0, "max_iter": 3000, "class_weight": "balanced", "solver": "lbfgs"}
    if name == "lgbm":
        # 50 bin seyrek özellikte süre için: 31 yaprak, ağaç başına özelliklerin %30'u (5 Ara 2026, bkz. PROTOKOL §12)
        return {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 31, "subsample": 0.9, "subsample_freq": 1,
                "colsample_bytree": 0.3, "force_col_wise": True, "class_weight": "balanced",
                "random_state": seed, "n_jobs": -1, "verbose": -1}
    if name == "shortcut":
        return {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 63, "subsample": 0.9, "subsample_freq": 1,
                "class_weight": "balanced", "random_state": seed, "n_jobs": -1, "verbose": -1}
    if name == "xgb":
        # Süre için: derinlik 6, 32 histogram kutusu, ağaç başına özelliklerin %30'u (5 Ara 2026)
        return {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 6, "max_bin": 32, "subsample": 0.9,
                "colsample_bytree": 0.3, "tree_method": "hist", "objective": "multi:softprob",
                "eval_metric": "mlogloss", "random_state": seed, "n_jobs": -1, "verbosity": 0}
    if name == "rf":
        return {"n_estimators": 200, "max_features": "sqrt", "class_weight": "balanced_subsample",
                "n_jobs": -1, "random_state": seed}
    if name == "mlp":
        return {"hidden_layer_sizes": (256,), "alpha": 1e-4, "batch_size": 256, "learning_rate_init": 1e-3,
                "max_iter": 30, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 3,
                "random_state": seed}
    raise ValueError(f"Bilinmeyen model: {name}")


def build(name: str, seed: int):
    p = params(name, seed)
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(**p)
    if name in ("lgbm", "shortcut"):
        from lightgbm import LGBMClassifier  # noqa: F811
        return LGBMClassifier(**p)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**p)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**p)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(**p)
    raise ValueError(name)


def fit(name: str, model, x, y: np.ndarray):
    if name == "xgb":
        model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(x, y)
    return model


def predict_proba(model, x) -> np.ndarray:
    return np.asarray(model.predict_proba(x), dtype=np.float64)
