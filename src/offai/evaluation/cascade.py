"""Kademeli sistem (hocanın önerisi): etiketsiz SLM skoru -> iki eşik -> belirsizler etiketli modele.

  s < t_low            -> benign      (SLM karar verir, etiket kullanılmaz)
  s >= t_high          -> saldırı     (SLM karar verir)
  t_low <= s < t_high  -> etiketli model (DeBERTa veya LR) karar verir

Bant kuralı (sonuçlar görülmeden sabitlendi): val'de emin-benign bölgedeki saldırı payı ve emin-saldırı
bölgedeki benign payı her biri en fazla MAX_ERR olacak; bu koşulu sağlayan EN GENİŞ bölgeler seçilir.
Bir bölge en az MIN_ZONE val örneği içermiyorsa o taraf kapatılır (her şey etiketli modele gider).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from offai.evaluation.operating import binary_macro_f1

MAX_ERR = 0.01
MIN_ZONE = 100


def _widest(score_sorted: np.ndarray, wrong_sorted: np.ndarray, max_err: float, min_zone: int) -> int:
    """Sıralı dizinin başından itibaren hata payı <= max_err olan en uzun önek uzunluğu (0 = yok)."""
    n = np.arange(1, len(score_sorted) + 1)
    share = np.cumsum(wrong_sorted) / n
    ok = (share <= max_err) & (n >= min_zone)
    # eşit skorlar bölünemez: önek yalnızca skor değiştiği yerde bitebilir
    boundary = np.r_[score_sorted[1:] != score_sorted[:-1], True]
    ok &= boundary
    return int(n[ok].max()) if ok.any() else 0


def choose_band(y_bin: np.ndarray, s: np.ndarray, max_err: float = MAX_ERR,
                min_zone: int = MIN_ZONE) -> dict[str, Any]:
    y, s = np.asarray(y_bin, int), np.asarray(s, float)
    asc = np.argsort(s, kind="stable")
    k_low = _widest(s[asc], y[asc] == 1, max_err, min_zone)
    t_low = float(np.nextafter(s[asc][k_low - 1], np.inf)) if k_low else float("-inf")
    desc = asc[::-1]
    k_high = _widest(s[desc], y[desc] == 0, max_err, min_zone)
    t_high = float(s[desc][k_high - 1]) if k_high else float("inf")
    if t_low > t_high:
        # Bölgeler çakışıyor (skor çok iyi ayrışıyor): her şeyi SLM'ye bırak ve eşiği çakışma aralığında
        # val hatasını en aza indiren noktaya koy (kural hataya izin verir ama gereksiz hata üretmesin).
        cand = np.unique(np.r_[t_high, s[(s >= t_high) & (s <= t_low)], t_low])
        errs = [int(((s >= c) != (y == 1)).sum()) for c in cand]
        t_low = t_high = float(cand[int(np.argmin(errs))])
    return {"t_low": t_low, "t_high": t_high, "max_err": max_err, "min_zone": min_zone}


def cascade_proba(s: np.ndarray, fallback_proba: np.ndarray, t_low: float, t_high: float,
                  first_proba: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Kademe çıktısı (3 sütun) ve 'yedek modele gitti' maskesi.

    first_proba yoksa (SLM): ilk aşamanın saldırı dediği satırlar [0, 1, 0] olur; tür ayrılmaz, kademe ikilidir.
    first_proba varsa (ör. LR): saldırı satırlarında ilk aşamanın tür olasılıkları korunur; kademe 3 sınıflıdır.
    """
    s = np.asarray(s, float)
    out = np.array(fallback_proba, dtype=np.float64, copy=True)
    low, high = s < t_low, s >= t_high
    out[low] = [1.0, 0.0, 0.0]
    if first_proba is None:
        out[high] = [0.0, 1.0, 0.0]
    else:
        att = np.asarray(first_proba, np.float64)[high][:, 1:]
        tot = att.sum(1, keepdims=True)
        att = np.where(tot > 0, att / np.where(tot > 0, tot, 1), 0.5)
        out[high] = np.c_[np.zeros(len(att)), att]
    return out, ~(low | high)


def cascade_summary(y_bin: np.ndarray, s: np.ndarray, fallback_proba: np.ndarray, band: dict[str, Any],
                    first_proba: np.ndarray | None = None) -> dict[str, Any]:
    y = np.asarray(y_bin, int)
    proba, routed = cascade_proba(s, fallback_proba, band["t_low"], band["t_high"], first_proba)
    pred = proba.argmax(1) != 0
    s = np.asarray(s, float)
    low, high = s < band["t_low"], s >= band["t_high"]

    def rate(m):
        return float(m.mean()) if m.size else None
    return {
        "n": int(len(y)),
        "slm_decided_share": float(1 - routed.mean()),
        "slm_benign_share": float(low.mean()), "slm_attack_share": float(high.mean()),
        "fallback_share": float(routed.mean()),
        "error_in_slm_benign_zone": rate(y[low] == 1) if low.any() else None,
        "error_in_slm_attack_zone": rate(y[high] == 0) if high.any() else None,
        "binary_macro_f1": binary_macro_f1(y, pred),
        "attack_recall": rate(pred[y == 1]) if (y == 1).any() else None,
        "benign_false_alarm_rate": rate(pred[y == 0]) if (y == 0).any() else None,
        "fallback_alone_binary_macro_f1": binary_macro_f1(y, np.asarray(fallback_proba).argmax(1) != 0),
    }


def coverage_curve(y_bin: np.ndarray, s: np.ndarray, fallback_proba: np.ndarray,
                   max_errs=(0.005, 0.01, 0.02, 0.05, 0.10, 0.20), min_zone: int = MIN_ZONE,
                   first_proba: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Betimleyici: farklı hata sınırlarında ilk aşamanın karar verdiği pay ve kademenin başarısı."""
    rows = []
    for e in max_errs:
        b = choose_band(y_bin, s, max_err=e, min_zone=min_zone)
        rows.append({"max_err": e, "t_low": b["t_low"], "t_high": b["t_high"],
                     **cascade_summary(y_bin, s, fallback_proba, b, first_proba)})
    return rows
