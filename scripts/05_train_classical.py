"""Aşama 2: Klasik modeller (kısayol baseline'ı, LR, LightGBM, XGBoost, RF, MLP), yalnızca val üzerinde.

Kullanım:
  python scripts/05_train_classical.py --quick          # duman testi: 1 seed, 5.000 train satırı (~birkaç dk)
  python scripts/05_train_classical.py                  # tam: 6 model x 5 seed (uzun sürebilir)
  python scripts/05_train_classical.py --models lr lgbm --seeds 42 43

Çıktılar: results/classical/ (hızlı modda results/classical_quick/)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.models.classical import MODEL_NAMES  # noqa: E402
from offai.training.classical import run  # noqa: E402

LABELS_TR = {"shortcut": "Kısayol\n(biçim)", "lr": "LogReg", "lgbm": "LightGBM", "xgb": "XGBoost",
             "rf": "RandomForest", "mlp": "MLP"}


def plot(summary, out: Path) -> None:
    names = [LABELS_TR.get(m, m) for m in summary["model"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, title, color in (
        (axes[0], "macro_f1", "Macro-F1 (val)", "#4C72B0"),
        (axes[1], "benign_false_alarm_rate", "Normal metinde yanlış alarm (val)", "#DD8452"),
    ):
        mean, std = summary[f"{col}_mean"], summary[f"{col}_std"].fillna(0)
        bars = ax.bar(names, mean, yerr=std, color=color, capsize=4)
        for b, v in zip(bars, mean):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle(f"Aşama 2 — val, {int(summary['n_seeds'].max())} seed ortalaması ± std (kilitli test değil)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 seed, 5.000 train satırı")
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    args = ap.parse_args()

    seeds = args.seeds or ([config.SEEDS[0]] if args.quick else list(config.SEEDS))
    out = config.RESULTS / ("classical_quick" if args.quick else "classical")
    train, val = load_split("train"), load_split("val")
    print(f"Ana sürüm: {config.PRIMARY_VARIANT} | train {len(train)} | val {len(val)} | "
          f"modeller {args.models} | seed'ler {seeds}{' | HIZLI MOD' if args.quick else ''}")

    t = time.perf_counter()
    summary = run(train, val, out, models=args.models, seeds=seeds,
                  train_subsample=5000 if args.quick else None)
    plot(summary, out / "val_comparison.png")

    cols = ["model", "n_seeds", "macro_f1_mean", "macro_f1_std", "benign_false_alarm_rate_mean",
            "attack_recall_mean", "f1_injection_mean", "f1_harmful_request_mean",
            "harmful_predicted_as_injection_mean", "train_seconds_mean"]
    cols = [c for c in cols if c in summary.columns]
    print("\n=== Val özeti (ortalama; std seed'ler arası) ===")
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nToplam süre: {(time.perf_counter() - t) / 60:.1f} dk")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
