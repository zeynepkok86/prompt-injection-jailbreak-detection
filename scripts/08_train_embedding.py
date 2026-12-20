"""Aşama 2b: Hazır cümle gömmeleri + LR / LightGBM (orta yol), yalnızca val. Kilitli setlere dokunmaz.

Kullanım:  python scripts/08_train_embedding.py
           python scripts/08_train_embedding.py --model sentence-transformers/all-MiniLM-L6-v2 --max-seq-length 256

İlk çalıştırmada gömme modeli indirilir (~90 MB) ve train+val gömmeleri hesaplanıp önbelleğe alınır
(GPU varsa GPU'da, birkaç dakika). Sonraki çalıştırmalar önbellekten okur.
Çıktılar: results/embedding/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.features.embeddings import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    DEFAULT_MAX_SEQ_LENGTH,
    encode_cached,
    truncation_share,
)
from offai.training.embedding import EMB_MODELS, run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    args = ap.parse_args()

    train, val = load_split("train"), load_split("val")
    slug = args.model.split("/")[-1]
    cache = config.DATA_INTERIM / "embeddings"
    print(f"Gömme modeli: {args.model} | max_seq_length {args.max_seq_length} | train {len(train)} | val {len(val)}")

    trunc = truncation_share(train["text"], args.model, args.max_seq_length)
    print(f"Token uzunluğu (train örneklemi): medyan {trunc['tokens_p50']:.0f}, p95 {trunc['tokens_p95']:.0f} | "
          f"kesilen oran %{100 * trunc['share_truncated']:.1f}")

    x_tr = encode_cached(train["text"], cache / f"{slug}_L{args.max_seq_length}_train.npy", args.model,
                         args.max_seq_length, args.batch_size)
    x_va = encode_cached(val["text"], cache / f"{slug}_L{args.max_seq_length}_val.npy", args.model,
                         args.max_seq_length, args.batch_size)
    print(f"Gömmeler: train {x_tr.shape}, val {x_va.shape}\n")

    out = config.RESULTS / "embedding"
    summary = run(x_tr, train["label"].to_numpy(int), x_va, val["label"].to_numpy(int), out, seeds=args.seeds)
    (out / "run_manifest.json").write_text(json.dumps({
        "embedding_model": args.model, "max_seq_length": args.max_seq_length, "truncation": trunc,
        "models": list(EMB_MODELS), "seeds": args.seeds, "note": "Yalnızca val. Kilitli setlere dokunulmadı.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["model", "n_seeds", "macro_f1_mean", "macro_f1_std", "benign_false_alarm_rate_mean",
            "f1_injection_mean", "f1_harmful_request_mean", "train_seconds_mean"]
    table = summary[[c for c in cols if c in summary.columns]]
    ref_path = config.RESULTS / "classical" / "val_summary.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        ref = ref[ref["model"].isin(["shortcut", "lr"])][[c for c in cols if c in ref.columns]]
        ref["model"] = ref["model"].map({"shortcut": "(A2) shortcut", "lr": "(A2) tfidf_lr"})
        table = pd.concat([ref, table], ignore_index=True)
    print("\n=== Val özeti: Aşama 2 referansları + gömme modelleri ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
