"""İki modelin aynı örnekler üzerindeki farkı: eşleştirilmiş bootstrap (Macro-F1)."""

from __future__ import annotations

from typing import Any

import numpy as np


def macro_f1_from_pred(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)  # (tp+fp) + (tp+fn)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return float(f1.mean())


def paired_bootstrap(y, pred_a, pred_b, k: int, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Fark = Macro-F1(A) - Macro-F1(B). Aynı yeniden örneklenmiş satırlar iki modele de uygulanır."""
    y, a, b = (np.asarray(v).astype(int) for v in (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = macro_f1_from_pred(y[idx], a[idx], k) - macro_f1_from_pred(y[idx], b[idx], k)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": macro_f1_from_pred(y, a, k) - macro_f1_from_pred(y, b, k),
        "ci95": [float(lo), float(hi)],
        "share_b_better_or_equal": float((diffs <= 0).mean()),
        "distinguishable": bool(lo > 0 or hi < 0),
        "n_boot": n_boot,
        "disagreements": int((a != b).sum()),
    }
