"""Aşama 3a: GPU duman testi. Asıl eğitimden önce hangi ayarın 6 GB'a sığdığını ve süresini ölçer.

Her model için:
  1. Train metinlerinin token uzunluğu dağılımı (512 sınırını aşan oran)
  2. Her (max_len, batch) için birkaç eğitim adımı: tepe GPU belleği, adım süresi, tahmini epoch süresi
Model ağırlıkları değişir ama kaydedilmez. Yalnızca train verisi kullanılır.

Kullanım:  python scripts/09_gpu_smoke.py
           python scripts/09_gpu_smoke.py --models distilbert --max-lens 256 --batch-sizes 16 32
Çıktı:     results/dl/gpu_smoke_<precision>.json
           python scripts/09_gpu_smoke.py --models deberta_small --max-lens 256 --precision fp32
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import logging  # noqa: E402

# transformers 5 eğitim modunda "kernels" paketinin tekrar eden uyarılarını gizle (eğitimi etkilemiyor)
logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402

MODELS = {"distilbert": "distilbert-base-uncased", "deberta_small": "microsoft/deberta-v3-small"}
SAFE_PEAK_GB = 5.0  # 6 GB kartta Windows ve sürücü payı bırakmak için


def token_stats(tok, texts) -> dict:
    lens = np.array([len(x) for x in tok(list(texts), add_special_tokens=True, truncation=False)["input_ids"]])
    return {"p50": float(np.percentile(lens, 50)), "p95": float(np.percentile(lens, 95)),
            "p99": float(np.percentile(lens, 99)), "share_over_256": float((lens > 256).mean()),
            "share_over_512": float((lens > 512).mean())}


def try_config(torch, model, tok, texts, labels, max_len, batch, steps, n_train, dtype) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    rng = np.random.default_rng(0)
    model.train()
    times, losses = [], []
    try:
        for step in range(steps):
            idx = rng.choice(len(texts), size=batch, replace=False)
            enc = tok([texts[i] for i in idx], truncation=True, max_length=max_len, padding="max_length",
                      return_tensors="pt").to("cuda")
            y = torch.tensor(labels[idx], device="cuda")
            torch.cuda.synchronize()
            t = time.perf_counter()
            if dtype is None:  # fp32 (TF32 matmul açık)
                out = model(**enc, labels=y)
            else:
                with torch.autocast("cuda", dtype=dtype):
                    out = model(**enc, labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if step >= 2:  # ilk adımlar ısınma
                times.append(time.perf_counter() - t)
            losses.append(float(out.loss.detach()))
        sec = float(np.mean(times))
        peak = torch.cuda.max_memory_allocated() / 1024**3
        bad = [i for i, v in enumerate(losses) if not np.isfinite(v)]
        return {"max_len": max_len, "batch": batch, "status": "ok", "peak_gb": round(peak, 2),
                "sec_per_step": round(sec, 3), "est_epoch_min": round(n_train / batch * sec / 60, 1),
                "loss_finite": not bad, "first_nonfinite_step": bad[0] if bad else None,
                "first_loss": losses[0], "fits_safely": peak <= SAFE_PEAK_GB}
    except torch.cuda.OutOfMemoryError:
        return {"max_len": max_len, "batch": batch, "status": "OOM"}
    finally:
        del opt
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--max-lens", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="auto: bf16 destekleniyorsa bf16. fp32: tam hassasiyet (TF32 matmul açık)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        sys.exit("DUR: CUDA görünmüyor. 00_check_env.py ile kontrol edin.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.precision == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.precision]
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} | hassasiyet: {dtype or 'fp32 (TF32)'} | adım/ayar: {args.steps}")

    train = load_split("train")
    sample = train.sample(3000, random_state=42)
    texts, labels = sample["text"].tolist(), sample["label"].to_numpy(np.int64)
    n_classes = len(config.labels())
    report = {"gpu": gpu, "dtype": str(dtype or "fp32"), "n_train": len(train), "models": {}}

    for key in args.models:
        name = MODELS[key]
        print(f"\n=== {key} ({name}) ===")
        try:
            tok = AutoTokenizer.from_pretrained(name)
        except Exception as e:  # DeBERTa-v3 tokenizer'ı sentencepiece ister
            print(f"Tokenizer yüklenemedi: {e}\n-> python -m pip install sentencepiece protobuf")
            report["models"][key] = {"error": str(e)}
            continue
        stats = token_stats(tok, texts)
        print(f"Token uzunluğu: medyan {stats['p50']:.0f}, p95 {stats['p95']:.0f}, p99 {stats['p99']:.0f} | "
              f">256: %{100 * stats['share_over_256']:.1f}, >512: %{100 * stats['share_over_512']:.1f}")
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_classes)
        dtypes = sorted({str(p.dtype) for p in model.parameters()})
        print(f"Kayıtlı parametre veri tipi: {dtypes} -> torch.float32")
        model = model.float().to("cuda")  # fp16 parametrede AdamW NaN üretir
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        results = []
        for L in args.max_lens:
            for B in args.batch_sizes:
                model.load_state_dict(initial)  # her ayar temiz ağırlıklarla başlar (NaN taşınmaz)
                r = try_config(torch, model, tok, texts, labels, L, B, args.steps, len(train), dtype)
                results.append(r)
                if r["status"] == "OOM":
                    print(f"  max_len {L:<4} batch {B:<3}: BELLEK YETMEDİ (OOM)")
                else:
                    nan = "" if r["loss_finite"] else f" (ilk NaN adımı: {r['first_nonfinite_step']}, ilk kayıp: {r['first_loss']:.3f})"
                    print(f"  max_len {L:<4} batch {B:<3}: tepe {r['peak_gb']:.2f} GB | {r['sec_per_step']:.3f} sn/adım | "
                          f"epoch ~{r['est_epoch_min']:.0f} dk | kayıp sonlu: {r['loss_finite']}{nan}"
                          f"{'' if r['fits_safely'] else '  (5 GB üstü, riskli)'}")
        ok = [r for r in results if r["status"] == "ok" and r["fits_safely"] and r["loss_finite"]]
        rec = None
        if ok:
            target_len = 256 if stats["p95"] <= 256 else 512
            cands = [r for r in ok if r["max_len"] == target_len] or ok
            rec = min(cands, key=lambda r: r["est_epoch_min"])
            print(f"  ÖNERİ: max_len {rec['max_len']}, batch {rec['batch']} (~{rec['est_epoch_min']:.0f} dk/epoch)")
        report["models"][key] = {"hf_name": name, "params_m": round(n_params, 1), "token_stats": stats,
                                 "results": results, "recommended": rec}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out = config.RESULTS / "dl" / f"gpu_smoke_{args.precision}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
