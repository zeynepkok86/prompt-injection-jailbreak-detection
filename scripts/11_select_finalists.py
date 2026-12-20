"""Aşama 3 sonu: Finalistlerin seçimi (yalnızca val; kilitli setlere dokunmaz).

Kural (PROTOKOL §9):
  - Her grupta val Macro-F1 ortalaması en yüksek model referanstır. Diğerleri eşleştirilmiş bootstrap
    (seed 42 tahminleri, 1.000 tekrar) ile karşılaştırılır; fark %95 GA'da 0'ı içeriyorsa ayırt edilemez.
  - Ayırt edilemeyenler arasında eğitimi en hızlı olan finalist olur.
  - Dondurulacak örnek: her finalistin seed 42 modeli (en iyi seed val'e bakılarak SEÇİLMEZ).
Ek olarak (bilgi amaçlı): derin öğrenme finalisti ile klasik finalist arasındaki fark raporlanır.

Kullanım:  python scripts/11_select_finalists.py
Çıktı:     results/finalists.json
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

FREEZE_SEED = 42
GROUPS = {
    "classical": (config.RESULTS / "classical", ["val_summary.csv"], {"shortcut"}),
    "embedding": (config.RESULTS / "embedding", ["val_summary.csv"], set()),
    "deep_learning": (config.RESULTS / "transformer", ["val_summary_*.csv"], set()),
}


def load_group(folder: Path, patterns: list[str], exclude: set[str]) -> tuple[pd.DataFrame, np.ndarray]:
    frames = [pd.read_csv(f) for p in patterns for f in sorted(folder.glob(p))]
    if not frames:
        raise FileNotFoundError(f"{folder} altında özet yok ({patterns})")
    summary = pd.concat(frames, ignore_index=True)
    summary = summary[~summary["model"].isin(exclude)].reset_index(drop=True)
    return summary, np.load(folder / "preds" / "y_val.npy")


def select(summary: pd.DataFrame, folder: Path, y: np.ndarray, k: int) -> dict:
    ranked = summary.sort_values("macro_f1_mean", ascending=False)
    ref = ranked.iloc[0]["model"]
    pred = {m: np.load(folder / "preds" / f"{m}_s{FREEZE_SEED}.npy").argmax(1) for m in ranked["model"]}
    comps = {m: paired_bootstrap(y, pred[ref], pred[m], k) for m in ranked["model"] if m != ref}
    tied = [ref] + [m for m, r in comps.items() if not r["distinguishable"]]
    speed = summary.set_index("model")["train_seconds_mean"]
    finalist = min(tied, key=lambda m: speed[m])
    return {"reference": ref, "comparisons": comps, "tied_with_reference": tied, "finalist": finalist,
            "finalist_val_macro_f1_mean": float(summary.set_index("model").loc[finalist, "macro_f1_mean"]),
            "finalist_train_seconds_mean": float(speed[finalist]), "pred": pred}


def main() -> None:
    k = len(config.labels())
    out, y_ref = {"freeze_seed": FREEZE_SEED, "rule": "PROTOKOL §9", "groups": {}}, None
    preds = {}
    for group, (folder, patterns, exclude) in GROUPS.items():
        if not folder.exists():
            print(f"[atla] {group}: {folder} yok")
            continue
        summary, y = load_group(folder, patterns, exclude)
        if y_ref is None:
            y_ref = y
        elif not np.array_equal(y, y_ref):
            sys.exit(f"DUR: {group} val etiketleri diğer gruplarla aynı değil.")
        r = select(summary, folder, y, k)
        preds[group] = r.pop("pred")
        out["groups"][group] = r
        print(f"\n=== {group} === referans: {r['reference']}")
        for m, c in r["comparisons"].items():
            print(f"  {r['reference']} - {m:<14} fark {c['diff']:+.4f}  %95 GA [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]  "
                  f"{'ayırt edilebilir' if c['distinguishable'] else 'ayırt edilemez'}")
        print(f"  FİNALİST: {r['finalist']} (val Macro-F1 {r['finalist_val_macro_f1_mean']:.4f}, "
              f"eğitim {r['finalist_train_seconds_mean']:.0f} sn)")

    if {"classical", "deep_learning"} <= set(out["groups"]):
        c_fin, d_fin = out["groups"]["classical"]["finalist"], out["groups"]["deep_learning"]["finalist"]
        r = paired_bootstrap(y_ref, preds["deep_learning"][d_fin], preds["classical"][c_fin], k)
        out["dl_vs_classical"] = {"dl": d_fin, "classical": c_fin, **r}
        print(f"\n=== Derin öğrenme vs klasik (bilgi) ===\n  {d_fin} - {c_fin}: fark {r['diff']:+.4f}  "
              f"%95 GA [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  "
              f"{'ayırt edilebilir' if r['distinguishable'] else 'ayırt edilemez'}  | farklı tahmin {r['disagreements']}")
        out["to_freeze"] = {
            "classical": {"model": c_fin, "seed": FREEZE_SEED, "note": "LR deterministik; train'de yeniden eğitilir"},
            "deep_learning": {"model": d_fin, "seed": FREEZE_SEED,
                              "path": str(config.ARTIFACTS / "models" / f"{d_fin}_s{FREEZE_SEED}")},
            "decision_rule": "argmax (eşik ayarı yok)",
        }
        print(f"\nDondurulacak: {c_fin} + {d_fin} (seed {FREEZE_SEED}), karar kuralı: argmax")

    path = config.RESULTS / "finalists.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {path}")


if __name__ == "__main__":
    main()
