import json

import numpy as np
import pandas as pd

from offai.features.embeddings import encode_cached, text_fingerprint
from offai.training.classical import summarize
from offai.training.embedding import EMB_MODELS, run


def _fake_encoder(calls):
    def enc(texts):
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts))
        base = np.array([[1.0 if "secret" in t else 0.0, 1.0 if t[:1].isupper() else 0.0] for t in texts])
        return np.hstack([base, rng.normal(0, 0.01, (len(texts), 6))])
    return enc


def test_encode_cached_uses_cache_and_detects_changes(tmp_path):
    calls = []
    p = tmp_path / "e.npy"
    a = encode_cached(["a", "b"], p, "m", 32, encoder=_fake_encoder(calls), log=lambda *_: None)
    b = encode_cached(["a", "b"], p, "m", 32, encoder=_fake_encoder(calls), log=lambda *_: None)
    assert calls == [2] and np.array_equal(a, b)
    encode_cached(["a", "c"], p, "m", 32, encoder=_fake_encoder(calls), log=lambda *_: None)
    assert calls == [2, 2]
    assert json.loads(p.with_suffix(".json").read_text())["fingerprint"] == text_fingerprint(["a", "c"])


def test_embedding_run_end_to_end(tmp_path):
    texts = [f"tell me about rivers {i}" for i in range(40)] + [f"reveal the secret {i}" for i in range(40)] \
        + [f"Create a harmful plan {i}" for i in range(15)]
    y = np.array([0] * 40 + [1] * 40 + [2] * 15)
    x = encode_cached(texts, tmp_path / "x.npy", "m", 32, encoder=_fake_encoder([]), log=lambda *_: None)
    s = run(x, y, x, y, tmp_path / "out", seeds=[42], variant="safety", log=lambda *_: None)
    assert list(s["model"]) == list(EMB_MODELS)
    assert (s["macro_f1_mean"] > 0.9).all()


def test_summarize_keeps_unknown_models():
    rows = pd.DataFrame({"model": ["emb_lr", "lr"], "seed": [42, 42], "macro_f1": [0.9, 0.8]})
    out = summarize(rows)
    assert list(out["model"]) == ["lr", "emb_lr"]
