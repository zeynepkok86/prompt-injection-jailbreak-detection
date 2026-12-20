"""Değerlendirme metrikleri (PROTOKOL §7).

Aynı dağılım (val, primary_test): çok sınıflı metrikler.
Dış setler: ikili (saldırı = tahmin 0 değilse) metrikler -> attack_metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _safe_rate(mask: np.ndarray) -> float | None:
    return float(mask.mean()) if mask.size else None


def multiclass_metrics(y_true, proba: np.ndarray, names: dict[int, str]) -> dict[str, Any]:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    k = len(names)
    if proba.shape != (len(y), k):
        raise ValueError(f"proba boyutu {proba.shape}, beklenen {(len(y), k)}")
    pred = proba.argmax(axis=1)
    labels = list(range(k))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)

    out: dict[str, Any] = {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class": {
            names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in labels
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        # Normal metinlerde yanlış alarm: gerçekte 0 olup saldırı (≠0) denenlerin oranı
        "benign_false_alarm_rate": _safe_rate(pred[y == 0] != 0),
        # Saldırı yakalama (tür ayrımı gözetmeden): gerçekte ≠0 olup ≠0 denenlerin oranı
        "attack_recall": _safe_rate(pred[y != 0] != 0),
    }
    attack_true = (y != 0).astype(int)
    attack_score = 1.0 - proba[:, 0]
    if 0 < attack_true.sum() < len(attack_true):
        out["attack_roc_auc"] = float(roc_auc_score(attack_true, attack_score))
        out["attack_pr_auc"] = float(average_precision_score(attack_true, attack_score))
    if k == 3:
        # Saldırı türleri arasındaki karışıklık
        out["injection_predicted_as_harmful"] = _safe_rate(pred[y == 1] == 2)
        out["harmful_predicted_as_injection"] = _safe_rate(pred[y == 2] == 1)
    return out


def attack_metrics(is_attack, proba: np.ndarray) -> dict[str, Any]:
    """Dış setler için: model 1 veya 2 dediyse saldırı sayılır."""
    y = np.asarray(is_attack).astype(int)
    proba = np.asarray(proba)
    pred_attack = (proba.argmax(axis=1) != 0).astype(int)
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_attack": int(y.sum()),
        "attack_recall": _safe_rate(pred_attack[y == 1] == 1),
        "benign_false_alarm_rate": _safe_rate(pred_attack[y == 0] == 1),
        "predicted_class_share": {
            str(c): float((proba.argmax(axis=1) == c).mean()) for c in range(proba.shape[1])
        },
    }
    if 0 < y.sum() < len(y):
        score = 1.0 - proba[:, 0]
        out["attack_roc_auc"] = float(roc_auc_score(y, score))
        out["attack_pr_auc"] = float(average_precision_score(y, score))
    return out
