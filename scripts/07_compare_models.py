"""Aşama 2c: Klasik finalist seçimi. Val Macro-F1'i en yüksek modeli diğerleriyle eşleştirilmiş
bootstrap ile karşılaştırır (seed 42 tahminleri, 1.000 tekrar). Kilitli setlere dokunmaz.

Kural (PROTOKOL §9): Fark %95 güven aralığında 0'ı içeriyorsa modeller ayırt edilemez sayılır;
ayırt edilemeyenler arasından en hızlı olan finalist olur.

Kullanım:  python scripts/07_compare_models.py
Çıktı:     results/classical/model_comparison.json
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
from offai.evaluation.compare import paired_bootstrap  # noqa: E402

RES = config.RESULTS / "classical"


def main() -> None:
    summary = pd.read_csv(RES / "val_summary.csv")
    content = summary[summary["model"] != "shortcut"].sort_values("macro_f1_mean", ascending=False)
    best = content.iloc[0]["model"]
    k = len(config.labels())
    seed = config.SEEDS[0]
    y = np.load(RES / "preds" / "y_val.npy")
    pred = {m: np.load(RES / "preds" / f"{m}_s{seed}.npy").argmax(1) for m in summary["model"]}
    speed = summary.set_index("model")["train_seconds_mean"]

    rows = {}
    print(f"Referans: {best} (val Macro-F1 ortalaması en yüksek)\n")
    print(f"{'model':<10}{'fark (ref - model)':>20}{'%95 GA':>24}{'ayırt edilebilir':>18}{'farklı tahmin':>15}")
    for m in content["model"]:
        if m == best:
            continue
        r = paired_bootstrap(y, pred[best], pred[m], k)
        rows[m] = r
        ga = f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
        print(f"{m:<10}{r['diff']:>+20.4f}{ga:>24}{'EVET' if r['distinguishable'] else 'hayır':>18}{r['disagreements']:>15}")

    tied = [best] + [m for m, r in rows.items() if not r["distinguishable"]]
    finalist = min(tied, key=lambda m: speed[m])
    print(f"\nReferanstan ayırt edilemeyenler: {tied}")
    print(f"Klasik finalist (aralarında en hızlı): {finalist}  ({speed[finalist]:.1f} sn)")

    out = {"reference": best, "seed": seed, "comparisons": rows, "tied_with_reference": tied,
           "classical_finalist": finalist, "rule": "PROTOKOL §9: ayırt edilemeyenler arasında en hızlı"}
    (RES / "model_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {RES / 'model_comparison.json'}")


if __name__ == "__main__":
    main()
