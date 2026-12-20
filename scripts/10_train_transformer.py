"""Aşama 3: Transformer ince ayarı, yalnızca val üzerinde izleme. Kilitli setlere dokunmaz.

Kullanım:
  python scripts/10_train_transformer.py --model distilbert --quick       # duman: 2.000 train, 1 epoch, 1 seed (~1-2 dk)
  python scripts/10_train_transformer.py --model distilbert               # tam: 3 epoch, 5 seed
  python scripts/10_train_transformer.py --model deberta_small --seeds 42 43 44
  Ayar değiştirmek için: --epochs --batch --lr --max-len --precision

Çıktılar: results/transformer/ (val_metrics.jsonl, history.jsonl, val_summary_<model>.csv, preds/)
Modeller: artifacts/models/<model>_s<seed>/   (Aşama 4'te kilitli testler için; --no-save ile kapatılır)
Aynı seed'i yeniden çalıştırırsanız özet son çalıştırmayı kullanır.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import logging  # noqa: E402

# transformers 5 eğitim modunda "kernels" paketinin tekrar eden uyarılarını gizle (eğitimi etkilemiyor)
logging.getLogger("kernels").setLevel(logging.ERROR)

from sklearn.model_selection import train_test_split  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.training.transformer import PRESETS, NonFiniteLossError, TrainConfig, run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(PRESETS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--max-len", type=int, dest="max_len")
    ap.add_argument("--precision", choices=["bf16", "fp32"])
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("UYARI: CUDA görünmüyor, eğitim CPU'da çok yavaş olur.")
    cfg = TrainConfig.from_preset(args.model, epochs=1 if args.quick else args.epochs, batch=args.batch,
                                  lr=args.lr, max_len=args.max_len, precision=args.precision)
    seeds = args.seeds or ([config.SEEDS[0]] if args.quick else list(config.SEEDS))
    train, val = load_split("train"), load_split("val")
    if args.quick:
        train, _ = train_test_split(train, train_size=2000, stratify=train["label"], random_state=config.SEEDS[0])
    out = config.RESULTS / ("transformer_quick" if args.quick else "transformer")
    models_dir = None if (args.quick or args.no_save) else config.ARTIFACTS / "models"
    print(f"Model: {cfg.hf_name} | max_len {cfg.max_len} | batch {cfg.batch} | lr {cfg.lr} | epoch {cfg.epochs} | "
          f"hassasiyet {cfg.precision} | seed'ler {seeds} | train {len(train)} | val {len(val)}"
          f"{' | HIZLI MOD' if args.quick else ''}")

    t = time.perf_counter()
    try:
        summary = run(cfg, train, val, out, seeds, models_dir=models_dir)
    except NonFiniteLossError as e:
        print(f"\nDUR: {e}")
        return 2
    cols = ["model", "n_seeds", "macro_f1_mean", "macro_f1_std", "benign_false_alarm_rate_mean",
            "f1_injection_mean", "f1_harmful_request_mean", "train_seconds_mean"]
    print("\n=== Val özeti ===")
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nToplam süre: {(time.perf_counter() - t) / 60:.1f} dk | Kaydedildi: {out}")
    if models_dir:
        print(f"Modeller: {models_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
