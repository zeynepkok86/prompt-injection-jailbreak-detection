"""Kaynak tüketimi tablosu (hocanın istediği): yalnızca val metinleri, kilitli setlere dokunmaz.

Önce:  python scripts/12_freeze.py        (kuru çalıştırma; artifacts/freeze_candidate.json yazar)
Sonra: python scripts/14_resource_profile.py [--n 1000] [--cpu-n-transformer 200]

Her model için: öğrenilen ve dondurulmuş parametre sayısı, diskteki boyut, ortalama eğitim süresi
(kayıtlı loglardan, seed ortalaması), CPU ve GPU'da 1.000 metin başına tahmin süresi, GPU tepe belleği,
val Macro-F1. Çıktı: results/resources/resource_table.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.locked import load_predictor  # noqa: E402
from offai.evaluation.resources import count_params, disk_mb, mean_train_seconds, measure_latency  # noqa: E402

# freeze model adı -> (log dosyası, log'daki model adı)
TRAIN_LOGS = {
    "lr": ("classical", "lr"), "shortcut_s42": ("classical", "shortcut"), "emb_lr": ("embedding", "emb_lr"),
    "deberta_small_s42": ("transformer", "deberta_small"), "distilbert_s42": ("transformer", "distilbert"),
    "lr_ibvs": ("ibvs", "lr_ibvs"),
}
GPU_KINDS = {"transformer", "embedding_lr", "hf_external", "slm_zeroshot"}
CPU_FAST = {"tfidf_lr", "tfidf_ibvs_lr", "shortcut", "ibvs_rule"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="ölçümde kullanılan val metni sayısı")
    ap.add_argument("--cpu-n-transformer", type=int, default=200,
                    help="transformer'ların CPU ölçümü için metin sayısı (yavaş olduğu için daha az)")
    ap.add_argument("--cpu-n-slm", type=int, default=50, help="SLM'nin CPU ölçümü için metin sayısı")
    ap.add_argument("--skip-slm-cpu", action="store_true", help="SLM'yi CPU'da ölçme (RAM yetmezse)")
    args = ap.parse_args()

    src = config.FREEZE_FILE if config.FREEZE_FILE.exists() else config.ARTIFACTS / "freeze_candidate.json"
    if not src.exists():
        sys.exit("DUR: Önce python scripts/12_freeze.py (kuru çalıştırma) çalıştırın.")
    rec = json.loads(src.read_text(encoding="utf-8"))
    models = rec["decision_rule"]["models"]

    import torch
    has_cuda = torch.cuda.is_available()
    val = load_split("val").sample(frac=1.0, random_state=42)
    texts = val["text"].astype(str).tolist()[: args.n]
    print(f"Kaynak: {src.name} | {len(texts)} val metni | GPU: "
          f"{torch.cuda.get_device_name(0) if has_cuda else 'yok'} | CPU iş parçacığı: {torch.get_num_threads()}")

    rows = []
    for mid, spec in models.items():
        if spec["kind"] == "cascade":
            continue
        print(f"\n{mid} ({spec['kind']})")
        p = count_params(spec)
        log = TRAIN_LOGS.get(mid)
        row = {"model": mid, "role": spec.get("role"), "kind": spec["kind"],
               "params_trainable": p.get("trainable"), "params_frozen": p.get("frozen"),
               "disk_mb": round(disk_mb(Path(spec["path"])), 2),
               "train_sec_mean": (mean_train_seconds(config.RESULTS / log[0] / "val_metrics.jsonl", log[1])
                                  if log else None),
               "val_macro_f1": None if spec.get("binary_only") else spec.get("val_macro_f1_recheck"),
               "val_binary_f1": spec.get("val_macro_f1_recheck") if spec.get("binary_only") else
               (spec.get("operating") or {}).get("val_binary_macro_f1_at_argmax")}
        n_cpu = {"slm_zeroshot": args.cpu_n_slm}.get(spec["kind"],
                                                       args.cpu_n_transformer if spec["kind"] in GPU_KINDS else len(texts))
        if spec["kind"] == "slm_zeroshot" and args.skip_slm_cpu:
            row["cpu_sec_per_1k"] = None
        else:
            fn, _ = load_predictor(spec, device="cpu", log=lambda *_: None)
            row["cpu_sec_per_1k"] = round(measure_latency(fn, texts[:n_cpu], repeats=1 if spec["kind"] == "slm_zeroshot" else 2)["sec_per_1k"], 3)
            print(f"   CPU: {row['cpu_sec_per_1k']} sn / 1.000 metin ({n_cpu} metinle ölçüldü)")
            del fn
        if has_cuda and spec["kind"] in GPU_KINDS:
            fn, _ = load_predictor(spec, device="cuda", log=lambda *_: None)
            lat = measure_latency(fn, texts, cuda=True)
            row["gpu_sec_per_1k"] = round(lat["sec_per_1k"], 3)
            row["gpu_peak_mb"] = round(lat["gpu_peak_mb"], 1)
            print(f"   GPU: {row['gpu_sec_per_1k']} sn / 1.000 metin, tepe bellek {row['gpu_peak_mb']} MB")
            del fn
            torch.cuda.empty_cache()
        rows.append(row)

    # Kademeler: ayrı ölçülmez, bileşenlerden hesaplanır (SLM her metinde + yedek yalnızca belirsizlerde)
    by = {r["model"]: r for r in rows}
    for mid, spec in models.items():
        if spec["kind"] != "cascade":
            continue
        slm, fb = by[spec.get("first", spec.get("slm"))], by[spec["fallback"]]
        share = spec.get("val_fallback_share")
        if share is None:
            share = json.loads(Path(spec["path"]).read_text(encoding="utf-8"))["cascades"][mid]["val"]["fallback_share"]
        share = float(share)

        def comb(key):
            a, b = slm.get(key), fb.get(key)
            if a is None or (isinstance(a, float) and pd.isna(a)):
                a = slm.get("cpu_sec_per_1k") if key == "gpu_sec_per_1k" else None  # LR GPU kullanmaz
            if a is None or (isinstance(a, float) and pd.isna(a)):
                return None
            b = 0.0 if b is None or (isinstance(b, float) and pd.isna(b)) else b
            return round(a + share * b, 3)
        rows.append({"model": mid, "role": "cascade", "kind": "cascade",
                     "params_trainable": (slm.get("params_trainable") or 0) + (fb.get("params_trainable") or 0),
                     "params_frozen": (slm.get("params_frozen") or 0) + (fb.get("params_frozen") or 0),
                     "disk_mb": round((slm.get("disk_mb") or 0) + (fb.get("disk_mb") or 0), 2),
                     "train_sec_mean": (slm.get("train_sec_mean") or 0) + (fb.get("train_sec_mean") or 0),
                     "val_macro_f1": spec.get("val_macro_f1_recheck") if not spec.get("binary_only") else None,
                     "val_binary_f1": spec.get("recorded_binary_f1"),
                     "cpu_sec_per_1k": comb("cpu_sec_per_1k"), "gpu_sec_per_1k": comb("gpu_sec_per_1k"),
                     "gpu_peak_mb": max(slm.get("gpu_peak_mb") or 0, fb.get("gpu_peak_mb") or 0) or None,
                     "fallback_share": round(share, 4), "note": "tahmini: ilk aşama + yedek x yedeğe giden pay"})

    df = pd.DataFrame(rows)
    base = df.loc[df["model"] == "lr"]
    if len(base):
        b = base.iloc[0]
        b_bin = models["lr"].get("operating", {}).get("val_binary_macro_f1_at_argmax")
        total = df["params_trainable"].fillna(0) + df["params_frozen"].fillna(0)
        df["params_x_lr"] = (total / (b["params_trainable"] or 1)).round(1)
        df["cpu_latency_x_lr"] = (df["cpu_sec_per_1k"] / b["cpu_sec_per_1k"]).round(1)
        df["macro_f1_gain_vs_lr"] = (df["val_macro_f1"] - b["val_macro_f1"]).round(4)
        if "val_binary_f1" in df and b_bin is not None:
            df["binary_f1_gain_vs_lr"] = (df["val_binary_f1"] - b_bin).round(4)
    out = config.RESULTS / "resources"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "resource_table.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== Kaynak tüketimi (val) ===")
    print(df.drop(columns=["kind"]).to_string(index=False))
    print(f"\nKaydedildi: {out / 'resource_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
