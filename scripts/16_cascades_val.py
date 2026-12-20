"""R2b: Kademelerin val'de kurulması + kapsama–hata eğrisi (yalnızca val; kilitli setlere dokunmaz).

Önce: 15_slm_val.py (SLM val skorları). İsteğe bağlı: 14_resource_profile.py (maliyet tahmini için).

Kademeler (PROTOKOL §12, 08.12.2026):
  cascade_slm_deberta    SLM -> DeBERTa, hata <= %1   BİRİNCİL (val görülmeden sabitlendi)
  cascade_slm_lr         SLM -> LR,      hata <= %1   BİRİNCİL (val görülmeden sabitlendi)
  cascade_slm05_deberta  SLM -> DeBERTa, hata <= %5   İKİNCİL (val sonucu görüldükten sonra eklendi)
  cascade_lr_deberta     LR  -> DeBERTa, hata <= %1   İKİNCİL (val sonucu görüldükten sonra eklendi; maliyet)
Eğri betimleyicidir: hiçbir eşik eğriden seçilmez.

Çıktı: results/cascade/cascades_val.json, coverage_curve.csv, coverage_curve.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.evaluation.cascade import MIN_ZONE, cascade_summary, choose_band, coverage_curve  # noqa: E402
from offai.evaluation.compare import macro_f1_from_pred  # noqa: E402
from offai.evaluation.operating import attack_score  # noqa: E402
from offai.models.slm import score_to_proba  # noqa: E402

SLM_ID = "slm_qwen15"
PRIMARY = "birincil (val görülmeden sabitlendi)"
SECONDARY = "ikincil (val sonucu görüldükten sonra eklendi)"
CASCADES = {
    "cascade_slm_deberta": (SLM_ID, "deberta_small_s42", 0.01, False, PRIMARY),
    "cascade_slm_lr": (SLM_ID, "lr", 0.01, False, PRIMARY),
    "cascade_slm05_deberta": (SLM_ID, "deberta_small_s42", 0.05, False, SECONDARY),
    "cascade_lr_deberta": ("lr", "deberta_small_s42", 0.01, True, SECONDARY + "; maliyet dengesi"),
}
CURVES = {"SLM -> DeBERTa": (SLM_ID, "deberta_small_s42", False), "LR -> DeBERTa": ("lr", "deberta_small_s42", True)}


def cost_lookup() -> dict[str, float]:
    """1.000 metin başına saniye: GPU varsa GPU, yoksa CPU (LR CPU'da çalışır)."""
    f = config.RESULTS / "resources" / "resource_table.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f).set_index("model")
    out = {}
    for m, r in df.iterrows():
        g = r.get("gpu_sec_per_1k")
        out[m] = float(g) if pd.notna(g) else float(r["cpu_sec_per_1k"])
    return out


def main() -> int:
    y = np.load(config.RESULTS / "classical" / "preds" / "y_val.npy")
    y_bin = (y != 0).astype(int)
    proba = {"lr": np.load(config.RESULTS / "classical" / "preds" / "lr_s42.npy"),
             "deberta_small_s42": np.load(config.RESULTS / "transformer" / "preds" / "deberta_small_s42.npy")}
    slm_f = config.RESULTS / "slm" / "val_scores.npy"
    if slm_f.exists():
        s = np.load(slm_f)
        if len(s) != len(y):
            sys.exit(f"DUR: SLM skor sayısı {len(s)} != val {len(y)} (15_slm_val.py'yi --limit OLMADAN çalıştırın)")
        proba[SLM_ID] = score_to_proba(s)
    else:
        print("UYARI: SLM skorları yok; yalnızca LR -> DeBERTa kurulacak.")
    cost = cost_lookup()
    k = len(config.labels())

    out_dir = config.RESULTS / "cascade"
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"min_zone": MIN_ZONE, "cascades": {}, "curves": {}}
    print(f"{'kademe':<24} {'hata sınırı':>11} {'1. aşama karar':>14} {'yedeğe':>7} {'ikili F1':>8} "
          f"{'yedek tek':>9} {'yanlış alarm':>12} {'sn/1.000':>9}  durum")
    for name, (first, fb, max_err, keep_type, status) in CASCADES.items():
        if first not in proba:
            continue
        sc = attack_score(proba[first])
        band = choose_band(y_bin, sc, max_err=max_err)
        fp = proba[first] if keep_type else None
        summ = cascade_summary(y_bin, sc, proba[fb], band, fp)
        entry = {"first": first, "fallback": fb, "band": band, "keep_type": keep_type, "status": status, "val": summ}
        if keep_type:
            from offai.evaluation.cascade import cascade_proba
            p3, _ = cascade_proba(sc, proba[fb], band["t_low"], band["t_high"], fp)
            entry["val_macro_f1"] = macro_f1_from_pred(y, p3.argmax(1), k)
        est = None
        if first in cost and fb in cost:
            est = cost[first] + summ["fallback_share"] * cost[fb]
            entry["est_sec_per_1k"] = est
        res["cascades"][name] = entry
        print(f"{name:<24} {max_err:>10.1%} {summ['slm_decided_share']:>14.1%} {summ['fallback_share']:>7.1%} "
              f"{summ['binary_macro_f1']:>8.4f} {summ['fallback_alone_binary_macro_f1']:>9.4f} "
              f"{summ['benign_false_alarm_rate']:>12.2%} {'—' if est is None else f'{est:.2f}':>9}  {status}")
        if keep_type:
            print(f"{'':<24} 3 sınıflı Macro-F1 {entry['val_macro_f1']:.4f} (DeBERTa tek başına "
                  f"{macro_f1_from_pred(y, proba[fb].argmax(1), k):.4f})")

    rows = []
    for label, (first, fb, keep_type) in CURVES.items():
        if first not in proba:
            continue
        cur = coverage_curve(y_bin, attack_score(proba[first]), proba[fb],
                             first_proba=proba[first] if keep_type else None)
        res["curves"][label] = cur
        for r in cur:
            rows.append({"kademe": label, "max_err": r["max_err"], "first_stage_share": r["slm_decided_share"],
                         "binary_macro_f1": r["binary_macro_f1"], "false_alarm": r["benign_false_alarm_rate"],
                         "attack_recall": r["attack_recall"],
                         "est_sec_per_1k": (cost[first] + r["fallback_share"] * cost[fb])
                         if first in cost and fb in cost else None})
    curve = pd.DataFrame(rows)
    curve.to_csv(out_dir / "coverage_curve.csv", index=False)
    print("\n=== Kapsama–hata eğrisi (betimleyici; eşik seçmek için KULLANILMAZ) ===")
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for label, g in curve.groupby("kademe"):
            ax[0].plot(g["max_err"] * 100, g["first_stage_share"] * 100, marker="o", label=label)
            ax[1].plot(g["max_err"] * 100, g["binary_macro_f1"], marker="o", label=label)
        ax[0].set(xscale="log", xlabel="Emin bölgelerde izin verilen hata (%)",
                  ylabel="İlk aşamanın karar verdiği metin (%)", title="Kapsama")
        ax[1].set(xscale="log", xlabel="Emin bölgelerde izin verilen hata (%)", ylabel="Kademe ikili Macro-F1",
                  title="Başarı")
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        for a in ax:
            a.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
            a.xaxis.set_minor_locator(NullLocator())
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.grid(alpha=0.3)
            a.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "coverage_curve.png", dpi=150)
        print(f"Grafik: {out_dir / 'coverage_curve.png'}")
    except Exception as e:  # noqa: BLE001
        print(f"[grafik çizilemedi: {e}]")

    (out_dir / "cascades_val.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float),
                                               encoding="utf-8")
    print(f"\nKaydedildi: {out_dir / 'cascades_val.json'} (12_freeze.py bunu dondurmaya ekler)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
