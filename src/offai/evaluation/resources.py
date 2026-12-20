"""Kaynak tüketimi: parametre sayısı, disk boyutu, eğitim süresi, tahmin gecikmesi, GPU belleği.

Yalnızca val metinleri kullanılır; kilitli setlere dokunulmaz.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


def disk_mb(path: Path) -> float:
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    return sum(f.stat().st_size for f in files) / 2**20


def count_params(spec: dict[str, Any]) -> dict[str, int | None]:
    """Öğrenilen parametre sayısı. Gömme modeli ayrı sayılır (dondurulmuş, eğitilmedi)."""
    import joblib

    kind, path = spec["kind"], Path(spec["path"])
    if kind == "ibvs_rule":
        from offai.features.ibvs import FEATURE_NAMES
        return {"trainable": 0, "frozen": 0, "note": f"{len(FEATURE_NAMES)} kural/özellik, elle ağırlıklı"}
    if kind in ("tfidf_lr", "tfidf_ibvs_lr"):
        obj = joblib.load(path)
        lr = obj["model"]
        return {"trainable": int(lr.coef_.size + lr.intercept_.size), "frozen": 0,
                "vocab": int(sum(len(t[1].vocabulary_) for t in obj["vectorizer"].transformer_list))}
    if kind == "shortcut":
        m = joblib.load(path)["model"]
        n_leaves = sum(t["num_leaves"] for t in m.booster_.dump_model()["tree_info"])
        return {"trainable": int(n_leaves), "frozen": 0, "note": "yaprak sayısı"}
    if kind == "embedding_lr":
        obj = joblib.load(path)
        lr = obj["model"][-1] if hasattr(obj["model"], "steps") else obj["model"]
        frozen = None
        try:
            from sentence_transformers import SentenceTransformer
            st = SentenceTransformer(obj["embed_model"], device="cpu")
            frozen = int(sum(p.numel() for p in st.parameters()))
        except Exception:  # noqa: BLE001 - çevrimdışı/indirilmemiş olabilir
            pass
        return {"trainable": int(lr.coef_.size + lr.intercept_.size), "frozen": frozen}
    if kind in ("transformer", "hf_external"):
        from transformers import AutoConfig, AutoModelForSequenceClassification
        cfg = AutoConfig.from_pretrained(path)
        m = AutoModelForSequenceClassification.from_config(cfg)
        n = int(sum(p.numel() for p in m.parameters()))
        return {"trainable": n if kind == "transformer" else 0, "frozen": 0 if kind == "transformer" else n}
    if kind == "slm_zeroshot":
        return {"trainable": 0, "frozen": spec.get("n_params")}
    raise ValueError(kind)


def mean_train_seconds(jsonl: Path, model: str) -> float | None:
    if not Path(jsonl).exists():
        return None
    vals = [json.loads(l)["train_seconds"] for l in Path(jsonl).read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("model") == model]
    return float(np.mean(vals)) if vals else None


def measure_latency(predict: Callable[[list[str]], Any], texts: list[str], repeats: int = 2,
                    cuda: bool = False) -> dict[str, float]:
    """1.000 metin başına saniye (ısınmadan sonra, tekrarların en iyisi) ve GPU tepe belleği (MB)."""
    torch = None
    if cuda:
        import torch
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    predict(texts[: min(32, len(texts))])  # ısınma
    best = float("inf")
    for _ in range(repeats):
        if torch is not None:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        predict(texts)
        if torch is not None:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    out = {"sec_per_1k": best / len(texts) * 1000}
    if torch is not None:
        out["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return out
