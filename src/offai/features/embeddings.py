"""Aşama 2b: Hazır cümle gömmeleri (önbellekli).

Varsayılan model: sentence-transformers/all-MiniLM-L6-v2 (22M parametre, 384 boyut, Apache-2.0).
Gömmeler data/interim/embeddings/ altında saklanır. Metinler değişirse (parmak izi tutmazsa) yeniden hesaplanır.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MAX_SEQ_LENGTH = 256


def text_fingerprint(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(str(t).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def _default_encoder(model_name: str, max_seq_length: int, batch_size: int, device: str | None):
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    st = SentenceTransformer(model_name, device=device)
    st.max_seq_length = max_seq_length

    def encode(texts: list[str]) -> np.ndarray:
        return st.encode(texts, batch_size=batch_size, show_progress_bar=True,
                         convert_to_numpy=True, normalize_embeddings=True)

    return encode, device


def encode_cached(
    texts: Sequence[str],
    cache_path: Path,
    model_name: str = DEFAULT_EMBED_MODEL,
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    batch_size: int = 128,
    device: str | None = None,
    encoder: Callable[[list[str]], np.ndarray] | None = None,
    log=print,
) -> np.ndarray:
    texts = [str(t) for t in texts]
    fp = text_fingerprint(texts)
    meta_path = cache_path.with_suffix(".json")
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") == fp and meta.get("model") == model_name \
                and meta.get("max_seq_length") == max_seq_length:
            log(f"[önbellek] {cache_path.name} ({meta['n']} x {meta['dim']})")
            return np.load(cache_path)
    used_device = device
    if encoder is None:
        encoder, used_device = _default_encoder(model_name, max_seq_length, batch_size, device)
    emb = np.asarray(encoder(texts), dtype=np.float32)
    if emb.shape[0] != len(texts):
        raise RuntimeError(f"Gömme sayısı {emb.shape[0]} != metin sayısı {len(texts)}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, emb)
    meta_path.write_text(json.dumps({
        "fingerprint": fp, "model": model_name, "max_seq_length": max_seq_length, "n": int(emb.shape[0]),
        "dim": int(emb.shape[1]), "device": used_device, "created_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    return emb


def truncation_share(texts: Sequence[str], model_name: str, max_seq_length: int, sample: int = 5000,
                     seed: int = 42) -> dict[str, float]:
    """Gömme modeline girerken max_seq_length'i aşan (kesilen) metinlerin oranı (örneklem üzerinde)."""
    from transformers import AutoTokenizer

    rng = np.random.default_rng(seed)
    texts = list(texts)
    idx = rng.choice(len(texts), size=min(sample, len(texts)), replace=False)
    tok = AutoTokenizer.from_pretrained(model_name)
    lens = np.array([len(x) for x in tok([texts[i] for i in idx], add_special_tokens=True,
                                         truncation=False)["input_ids"]])
    return {"sample": int(len(idx)), "tokens_p50": float(np.percentile(lens, 50)),
            "tokens_p95": float(np.percentile(lens, 95)),
            "share_truncated": float((lens > max_seq_length).mean())}
