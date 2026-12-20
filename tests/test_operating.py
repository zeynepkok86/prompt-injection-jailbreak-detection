import numpy as np
import pytest

from offai.evaluation import operating as O


def _toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    s = np.where(y == 0, rng.beta(2, 5, n), rng.beta(5, 2, n))
    p0 = 1 - s
    proba = np.c_[p0, s * 0.6, s * 0.4]
    return y, proba


def test_threshold_respects_target_fpr_on_val():
    y, p = _toy()
    yb, s = (y != 0).astype(int), O.attack_score(p)
    for f in O.FPR_LEVELS:
        t = O.threshold_at_fpr(yb, s, f)
        assert O.binary_rates(yb, s, t)["fpr"] <= f + 1e-12


def test_roc_tpr_matches_threshold_tpr_when_no_ties():
    y, p = _toy()
    yb, s = (y != 0).astype(int), O.attack_score(p)
    t = O.threshold_at_fpr(yb, s, 0.05)
    assert O.tpr_at_fpr_roc(yb, s, 0.05) == pytest.approx(O.binary_rates(yb, s, t)["tpr"], abs=1e-9)


def test_f1_threshold_is_at_least_as_good_as_half():
    y, p = _toy()
    yb, s = (y != 0).astype(int), O.attack_score(p)
    t = O.f1_optimal_threshold(yb, s)
    assert O.binary_macro_f1(yb, s >= t) >= O.binary_macro_f1(yb, s >= 0.5) - 1e-12


def test_temperature_reduces_ece_for_overconfident_model():
    rng = np.random.default_rng(1)
    n = 3000
    y = rng.integers(0, 3, n)
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), y] += 1.0
    over = np.exp(logits * 4)                       # aşırı emin
    over /= over.sum(1, keepdims=True)
    r = O.crossfit_ece(y, over)
    assert r["ece_after_crossfit"] < r["ece_before"]
    assert O.fit_temperature(y, over) > 1.5


def test_val_package_and_locked_metrics():
    y, p = _toy()
    op = O.val_operating_points(y, p)
    assert set(op["thresholds_at_fpr"]) == {"0.01", "0.05", "0.1"}
    assert op["fp_budget_at_fpr"]["0.01"] == int(np.floor(0.01 * (y == 0).sum()))
    y2, p2 = _toy(seed=5)
    m = O.locked_operating_metrics((y2 != 0).astype(int), p2, op)
    d = m["deployment_at_val_threshold"]["0.05"]
    assert 0 <= d["fpr"] <= 0.15 and 0 < d["tpr"] <= 1


def test_all_benign_set_reports_fpr_only():
    y, p = _toy()
    op = O.val_operating_points(y, p)
    m = O.locked_operating_metrics(np.zeros(50, int), p[:50], op)
    assert m["deployment_at_val_threshold"]["0.01"]["tpr"] is None
    assert m["roc_tpr_at_fpr"]["0.01"] is None
