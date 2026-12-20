"""v3 eğitimi (post-hoc): 4 sınıf (benign / injection / harmful_request / jailbreak), train_v3 + val_v3.

  python scripts/27_train_v3.py --lr         # LR-v3 (~1 dk)
  python scripts/27_train_v3.py --deberta    # DeBERTa-v3, seed 42, 3 epoch (~50 dk, GPU)
Ayarlar v1/v2 ile aynı. Çıktı: artifacts/models/v3/, results/v3/
"""

from __future__ import annotations

import argparse
import functools
import builtins
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402
from offai.features.text_features import fit_tfidf  # noqa: E402
from offai.models import classical as cm  # noqa: E402
from offai.training.transformer import PRESETS, TrainConfig, run  # noqa: E402

SEED, VARIANT = 42, "safety_jb"
print = functools.partial(builtins.print, flush=True)  # noqa: A001  (dosyaya yönlendirmede ilerleme anında görünsün)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", action="store_true")
    ap.add_argument("--deberta", action="store_true")
    ap.add_argument("--data", choices=["v3", "v4"], default="v3", help="v4: + ToxicChat (29_build_v4_data)")
    ap.add_argument("--batch", type=int, default=None, help="düşük GPU belleği için ör. 8")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--eval-batch", type=int, default=None, help="ör. 32")
    args = ap.parse_args()
    if not (args.lr or args.deberta):
        sys.exit("--lr ve/veya --deberta verin.")
    V = args.data
    train, val = load_split(f"train_{V}"), load_split(f"val_{V}")
    names = config.labels(VARIANT)
    y_tr, y_va = train["label"].to_numpy(int), val["label"].to_numpy(int)
    mdir, out = config.ARTIFACTS / "models" / V, config.RESULTS / V
    mdir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    print(f"train_{V} {len(train)} | val_{V} {len(val)} | sınıflar {train['label'].value_counts().sort_index().to_dict()}")

    if args.lr:
        t0 = time.perf_counter()
        vec, x = fit_tfidf(train["text"])
        lr = cm.fit("lr", cm.build("lr", SEED), x, y_tr)
        secs = time.perf_counter() - t0
        joblib.dump({"vectorizer": vec, "model": lr, "variant": VARIANT}, mdir / f"lr_tfidf_{V}.joblib")
        p = lr.predict_proba(vec.transform(val["text"]))
        m = multiclass_metrics(y_va, p, names)
        (out / f"lr_{V}_val.json").write_text(json.dumps({"train_seconds": secs, "metrics": m}, indent=2, default=float),
                                            encoding="utf-8")
        pc = m["per_class"]
        print(f"LR-{V}: val Macro-F1 {m['macro_f1']:.4f} | yanlış alarm {m['benign_false_alarm_rate']:.2%} | "
              f"jailbreak F1 {pc['jailbreak']['f1']:.3f} (yakalama {pc['jailbreak']['recall']:.3f}) | {secs:.0f} sn")

    if args.deberta:
        p = dict(PRESETS["deberta_small"])
        for k, v in (("batch", args.batch), ("max_len", args.max_len), ("eval_batch", args.eval_batch)):
            if v is not None:
                p[k] = v
        p["log_every"] = 100
        cfg = TrainConfig(key=f"deberta_small_{V}", **p)
        print(f"DeBERTa-{V} eğitiliyor ({VARIANT}): {cfg}")
        summary = run(cfg, train, val, out / "transformer", seeds=[SEED], variant=VARIANT, models_dir=mdir, log=print)
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
