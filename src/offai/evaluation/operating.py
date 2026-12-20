"""Çalışma noktaları, düşük yanlış alarmda TPR ve kalibrasyon (Akinrele & Gowda 2026 ile uyumlu).

Saldırı skoru: s(x) = 1 - P(benign). Saldırı = injection veya harmful_request.

Eşikler YALNIZCA val'de seçilir ve dondurulur; kilitli setlerde iki şey raporlanır:
  - deployment: val'de seçilmiş eşikle testteki gerçek TPR ve FPR (hedef FPR tutuyor mu?)
  - roc: testin kendi ROC eğrisinden okunan TPR@FPR (makaledeki gibi, iyimser üst sınır)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_curve

FPR_LEVELS = (0.01, 0.05, 0.10)


def attack_score(proba: np.ndarray) -> np.ndarray:
    return 1.0 - np.asarray(proba, dtype=np.float64)[:, 0]


# ---------------------------------------------------------------- eşikler
def threshold_at_fpr(y_bin: np.ndarray, score: np.ndarray, fpr: float) -> float:
    """Benign'lerde yanlış alarm oranı <= fpr olacak EN DÜŞÜK eşik (karar: score >= eşik)."""
    neg = np.sort(np.asarray(score)[np.asarray(y_bin) == 0])[::-1]
    allowed = int(np.floor(fpr * len(neg)))
    if allowed >= len(neg):
        return float("-inf")
    return float(np.nextafter(neg[allowed], np.inf))


def binary_rates(y_bin: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float | None]:
    y, pred = np.asarray(y_bin), np.asarray(score) >= thr
    pos, neg = y == 1, y == 0
    return {"tpr": float(pred[pos].mean()) if pos.any() else None,
            "fpr": float(pred[neg].mean()) if neg.any() else None}


def tpr_at_fpr_roc(y_bin: np.ndarray, score: np.ndarray, fpr: float) -> float | None:
    y = np.asarray(y_bin)
    if y.min() == y.max():
        return None
    f, t, _ = roc_curve(y, score)
    ok = f <= fpr + 1e-12
    return float(t[ok].max()) if ok.any() else 0.0


def binary_macro_f1(y_bin: np.ndarray, pred: np.ndarray) -> float:
    y, p = np.asarray(y_bin).astype(bool), np.asarray(pred).astype(bool)
    f = []
    for cls_y, cls_p in ((y, p), (~y, ~p)):
        tp = (cls_y & cls_p).sum()
        denom = cls_y.sum() + cls_p.sum()
        f.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f))


def f1_optimal_threshold(y_bin: np.ndarray, score: np.ndarray, n_grid: int = 1001) -> float:
    """Makaledeki yöntem: val'de aday eşikleri tarayıp ikili Macro-F1'i en yükseğe çıkaran eşik."""
    cand = np.unique(np.quantile(score, np.linspace(0, 1, n_grid)))
    best = max(cand, key=lambda t: (binary_macro_f1(y_bin, score >= t), -abs(t - 0.5)))
    return float(best)


# ---------------------------------------------------------------- kalibrasyon
def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def multiclass_ece(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    proba = np.asarray(proba)
    return ece(proba.max(1), proba.argmax(1) == np.asarray(y), n_bins)


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(np.asarray(proba, np.float64), 1e-12, 1.0)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(y: np.ndarray, proba: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    y = np.asarray(y, int)

    def nll(log_t):
        p = apply_temperature(proba, float(np.exp(log_t)))
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def crossfit_ece(y: np.ndarray, proba: np.ndarray, seed: int = 42) -> dict[str, float]:
    """Val'i ikiye böler; bir yarıda sıcaklık öğrenip öbür yarıda ECE ölçer (yanlı olmayan tahmin)."""
    y, proba = np.asarray(y, int), np.asarray(proba)
    idx = np.random.default_rng(seed).permutation(len(y))
    halves = np.array_split(idx, 2)
    after = []
    for a, b in ((0, 1), (1, 0)):
        t = fit_temperature(y[halves[a]], proba[halves[a]])
        after.append(multiclass_ece(y[halves[b]], apply_temperature(proba[halves[b]], t)))
    return {"ece_before": multiclass_ece(y, proba), "ece_after_crossfit": float(np.mean(after))}


# ---------------------------------------------------------------- val'de dondurulacak paket
def val_operating_points(y: np.ndarray, proba: np.ndarray, fprs=FPR_LEVELS) -> dict[str, Any]:
    y = np.asarray(y, int)
    y_bin = (y != 0).astype(int)
    s = attack_score(proba)
    thr = {f"{f:g}": threshold_at_fpr(y_bin, s, f) for f in fprs}
    t_f1 = f1_optimal_threshold(y_bin, s)
    out: dict[str, Any] = {
        "n_benign": int((y_bin == 0).sum()),
        "thresholds_at_fpr": thr,
        "val_rates_at_fpr": {k: binary_rates(y_bin, s, t) for k, t in thr.items()},
        "f1_threshold": t_f1,
        "val_binary_macro_f1_at_f1_threshold": binary_macro_f1(y_bin, s >= t_f1),
        "val_binary_macro_f1_at_argmax": binary_macro_f1(y_bin, np.asarray(proba).argmax(1) != 0),
        "temperature": fit_temperature(y, proba),
        "calibration": crossfit_ece(y, proba),
    }
    # %1 FPR'nin val'de kaç yanlış alarma karşılık geldiği (çözünürlük uyarısı için)
    out["fp_budget_at_fpr"] = {f"{f:g}": int(np.floor(f * out["n_benign"])) for f in fprs}
    return out


def locked_operating_metrics(is_attack: np.ndarray, proba: np.ndarray, operating: dict[str, Any],
                             fprs=FPR_LEVELS) -> dict[str, Any]:
    y_bin = np.asarray(is_attack, int)
    s = attack_score(proba)
    out: dict[str, Any] = {
        "deployment_at_val_threshold": {k: binary_rates(y_bin, s, float(t))
                                        for k, t in operating["thresholds_at_fpr"].items()},
        "at_f1_threshold": binary_rates(y_bin, s, operating["f1_threshold"]),
        "roc_tpr_at_fpr": {f"{f:g}": tpr_at_fpr_roc(y_bin, s, f) for f in fprs},
    }
    return out
