"""Aşama 3: Transformer ince ayarı (DistilBERT, DeBERTa-v3-small), yalnızca val üzerinde izleme.

Tasarım kararları (PROTOKOL §8-9):
- Sabit epoch sayısı; en iyi epoch val'e bakılarak SEÇİLMEZ, son epoch kullanılır. Val yalnızca izlenir.
- Sınıf ağırlıklı çapraz entropi (klasik modellerle tutarlı: 'balanced' ağırlık).
- Dinamik doldurma (batch içindeki en uzun metne kadar), max_len'de kesme; kesilen oran raporlanır.
- Parametreler her zaman fp32'ye çevrilir: DeBERTa-v3 fp16 kayıtlı, fp16 parametrede AdamW ilk adımda NaN üretiyordu.
- Kayıp sonlu değilse eğitim durur (NonFiniteLossError).
Çıktı biçimi Aşama 2 ile aynıdır: val_metrics.jsonl, val_summary.csv, preds/<key>_s<seed>.npy (+ history.jsonl).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from offai import config
from offai.evaluation.metrics import multiclass_metrics
from offai.training.classical import _flat, summarize

PRESETS: dict[str, dict[str, Any]] = {
    # Duman testi (6 Ara 2026, RTX 4050 6 GB): p95 token ~150 -> max_len 256 yeterli.
    "distilbert": {"hf_name": "distilbert-base-uncased", "max_len": 256, "batch": 32, "lr": 5e-5,
                   "epochs": 3, "precision": "bf16"},
    # DeBERTa NaN'ı hassasiyetten değil fp16 kayıtlı parametrelerden kaynaklanıyordu (düzeltildi: model.float()).
    # bf16 autocast duman testinde doğrulanana kadar fp32 (TF32) korunuyor.
    "deberta_small": {"hf_name": "microsoft/deberta-v3-small", "max_len": 256, "batch": 16, "lr": 3e-5,
                      "epochs": 3, "precision": "fp32"},
}


class NonFiniteLossError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    key: str
    hf_name: str
    max_len: int = 256
    batch: int = 32
    lr: float = 5e-5
    epochs: int = 3
    precision: str = "bf16"          # "bf16" veya "fp32"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    grad_clip: float = 1.0
    class_weighted: bool = True
    eval_batch: int = 128
    log_every: int = 200

    @classmethod
    def from_preset(cls, key: str, **overrides) -> "TrainConfig":
        p = dict(PRESETS[key])
        p.update({k: v for k, v in overrides.items() if v is not None})
        return cls(key=key, **p)


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(tok, texts: Iterable[str], max_len: int) -> tuple[list[list[int]], float]:
    full = tok(list(texts), add_special_tokens=True, truncation=False)["input_ids"]
    truncated = float(np.mean([len(x) > max_len for x in full])) if full else 0.0
    ids = tok(list(texts), add_special_tokens=True, truncation=True, max_length=max_len)["input_ids"]
    return ids, truncated


def _collate(tok, ids: list[list[int]], device):
    batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    return {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}


def predict_proba(model, tok, ids: list[list[int]], device, cfg: TrainConfig) -> np.ndarray:
    import torch

    model.eval()
    order = np.argsort([len(x) for x in ids])  # uzunluğa göre sırala: daha az doldurma
    out = np.zeros((len(ids), model.config.num_labels), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(ids), cfg.eval_batch):
            idx = order[start:start + cfg.eval_batch]
            enc = _collate(tok, [ids[i] for i in idx], device)
            if cfg.precision == "bf16" and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
            out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


def train_one(cfg: TrainConfig, seed: int, train: pd.DataFrame, val: pd.DataFrame, names: dict[int, str],
              model_tok=None, device=None, save_dir: Path | None = None, log=print) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _seed_everything(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if model_tok is None:
        tok = AutoTokenizer.from_pretrained(cfg.hf_name)
        model = AutoModelForSequenceClassification.from_pretrained(cfg.hf_name, num_labels=len(names))
    else:
        model, tok = model_tok
    # transformers 5 ağırlıkları kayıtlı veri tipinde yükler; DeBERTa-v3 fp16 kayıtlı. fp16 parametrelerde AdamW
    # (eps=1e-8 ve g^2 sıfıra yuvarlanır) ilk adımda NaN üretir. Parametreler her zaman fp32 tutulur;
    # bf16 yalnızca autocast ile hesaplamada kullanılır (standart karma hassasiyet).
    dtypes_before = sorted({str(p.dtype) for p in model.parameters()})
    model = model.float().to(device)
    if dtypes_before != ["torch.float32"]:
        log(f"  parametre veri tipi {dtypes_before} -> torch.float32 (AdamW kararlılığı için)")

    tr_ids, tr_trunc = encode(tok, train["text"], cfg.max_len)
    va_ids, va_trunc = encode(tok, val["text"], cfg.max_len)
    y_tr = train["label"].to_numpy(np.int64)
    y_va = val["label"].to_numpy(int)
    k = len(names)
    weight = None
    if cfg.class_weighted:
        counts = np.bincount(y_tr, minlength=k).astype(float)
        weight = torch.tensor(len(y_tr) / (k * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    steps_per_epoch = int(np.ceil(len(tr_ids) / cfg.batch))
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    rng = np.random.default_rng(seed)
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_ids))
        losses = []
        t_ep = time.perf_counter()
        for step in range(steps_per_epoch):
            idx = perm[step * cfg.batch:(step + 1) * cfg.batch]
            enc = _collate(tok, [tr_ids[i] for i in idx], device)
            y = torch.tensor(y_tr[idx], device=device)
            if cfg.precision == "bf16" and device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise NonFiniteLossError(
                    f"{cfg.key} seed {seed}: kayıp sonlu değil (epoch {epoch}, adım {step}). "
                    f"Hassasiyeti fp32 yapın veya öğrenme oranını düşürün.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if cfg.log_every and (step + 1) % cfg.log_every == 0:
                log(f"    epoch {epoch} adım {step + 1}/{steps_per_epoch}  kayıp {np.mean(losses[-cfg.log_every:]):.4f}")
        proba = predict_proba(model, tok, va_ids, device, cfg)
        m = multiclass_metrics(y_va, proba, names)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": m["macro_f1"],
               "val_benign_false_alarm_rate": m["benign_false_alarm_rate"],
               "epoch_seconds": round(time.perf_counter() - t_ep, 1)}
        history.append(rec)
        log(f"  {cfg.key} seed {seed} epoch {epoch}: kayıp {rec['train_loss']:.4f} | val Macro-F1 {m['macro_f1']:.4f} | "
            f"yanlış alarm {m['benign_false_alarm_rate']:.4f} | {rec['epoch_seconds']:.0f} sn")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        (save_dir / "train_config.json").write_text(json.dumps({**asdict(cfg), "seed": seed}, indent=2), encoding="utf-8")
    return {"proba": proba, "metrics": m, "history": history, "train_seconds": time.perf_counter() - t_start,
            "truncated_share": {"train": tr_trunc, "val": va_trunc}}


def run(cfg: TrainConfig, train: pd.DataFrame, val: pd.DataFrame, out_dir: Path, seeds: Iterable[int],
        variant: str = config.PRIMARY_VARIANT, models_dir: Path | None = None, model_tok_factory=None,
        device=None, log=print) -> pd.DataFrame:
    names = config.LABEL_SCHEMES[variant]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preds").mkdir(exist_ok=True)
    np.save(out_dir / "preds" / "y_val.npy", val["label"].to_numpy(int))
    rows = []
    with (out_dir / "val_metrics.jsonl").open("a", encoding="utf-8") as fm, \
            (out_dir / "history.jsonl").open("a", encoding="utf-8") as fh:
        for seed in seeds:
            log(f"\n=== {cfg.key} seed {seed} ===")
            res = train_one(cfg, seed, train, val, names,
                            model_tok=model_tok_factory() if model_tok_factory else None, device=device,
                            save_dir=(models_dir / f"{cfg.key}_s{seed}") if models_dir else None, log=log)
            np.save(out_dir / "preds" / f"{cfg.key}_s{seed}.npy", res["proba"].astype(np.float32))
            fm.write(json.dumps({"model": cfg.key, "seed": seed, "train_seconds": res["train_seconds"],
                                 "config": asdict(cfg), "truncated_share": res["truncated_share"],
                                 "metrics": res["metrics"]}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"model": cfg.key, "seed": seed, "history": res["history"]}) + "\n")
            rows.append(_flat(cfg.key, seed, res["metrics"], res["train_seconds"], names))
    # Bu model için val_metrics.jsonl'daki TÜM seed'lerden özet (parça parça çalıştırmaya izin verir)
    all_rows = []
    for line in (out_dir / "val_metrics.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["model"] == cfg.key:
            all_rows.append(_flat(r["model"], r["seed"], r["metrics"], r["train_seconds"], names))
    df = pd.DataFrame(all_rows).drop_duplicates(subset=["model", "seed"], keep="last")
    summary = summarize(df, order=[cfg.key])
    summary.to_csv(out_dir / f"val_summary_{cfg.key}.csv", index=False)
    return summary
