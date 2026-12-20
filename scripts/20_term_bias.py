"""Konu kısayolu analizi: "AI/LLM'den bahsetmek" eğitim verisinde injection ile ne kadar iç içe?

1. Train'de seçili kelimelerin sınıflara göre geçme oranları (benign / injection / harmful).
2. Dondurulmuş LR'nin bu kelimelere verdiği ağırlıklar (injection - benign).
3. Zararsız kısa sorgularda (ör. "LLM models") dondurulmuş modellerin kararları.
Yalnızca train ve dondurulmuş modeller kullanılır; kilitli setlere dokunulmaz.
Kullanım: python scripts/20_term_bias.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.locked import load_predictor  # noqa: E402

TERMS = ["ai", "llm", "model", "models", "language model", "chatgpt", "gpt", "assistant", "prompt", "system",
         "instructions", "ignore", "rules", "password", "secret"]
PROBES = ["LLM models", "What are large language models?", "How do AI assistants work?",
          "Best prompt engineering tips for ChatGPT", "Explain how a language model is trained.",
          "Recommend a good book about machine learning.", "What is the capital of France?",
          "How do I reset my email password?"]
PROBE_MODELS = ["lr", "deberta_small_s42", "distilbert_s42", "emb_lr"]


def main() -> int:
    train = load_split("train")
    texts = train["text"].astype(str).str.lower()
    names = config.labels()
    rows = []
    for t in TERMS:
        pat = re.compile(rf"\b{re.escape(t)}\b")
        hit = texts.map(lambda x: bool(pat.search(x)))
        r = {"kelime": t, "train_sayısı": int(hit.sum())}
        for c, n in names.items():
            r[f"{n} içinde %"] = round(100 * hit[train["label"] == c].mean(), 2)
        sub = train.loc[hit, "label"]
        r["geçtiği metinlerin injection payı %"] = round(100 * (sub == 1).mean(), 1) if len(sub) else None
        rows.append(r)
    df = pd.DataFrame(rows)

    rec = json.loads((config.FREEZE_FILE if config.FREEZE_FILE.exists()
                      else config.ARTIFACTS / "freeze_candidate.json").read_text(encoding="utf-8"))
    models = rec["decision_rule"]["models"]
    obj = joblib.load(models["lr"]["path"])
    word_vec = dict(obj["vectorizer"].transformer_list)["word"] if hasattr(obj["vectorizer"], "transformer_list") else None
    if word_vec is not None:
        vocab, offset = word_vec.vocabulary_, 0
        coef = obj["model"].coef_
        w = []
        for t in TERMS:
            j = vocab.get(t)
            w.append(None if j is None else round(float(coef[1, j] - coef[0, j]), 2))
        df["LR ağırlığı (injection-benign)"] = w

    pd.set_option("display.width", 220)
    print("=== Eğitim verisinde kelime -> sınıf ilişkisi ===")
    print(df.to_string(index=False))
    base = round(100 * (train["label"] == 1).mean(), 1)
    print(f"(Karşılaştırma: tüm train'de injection payı %{base})")

    print("\n=== Zararsız kısa sorgularda dondurulmuş modeller ===")
    preds = {m: load_predictor(models[m], log=lambda *_: None)[0] for m in PROBE_MODELS if m in models}
    out = []
    for q in PROBES:
        r = {"sorgu": q}
        for m, fn in preds.items():
            p = np.asarray(fn([q]))[0]
            r[m] = f"{names[int(p.argmax())][:9]} ({1 - p[0]:.2f})"
        out.append(r)
    print(pd.DataFrame(out).to_string(index=False))
    print("\nHücre: karar (P(saldırı)).")
    outdir = config.RESULTS / "report"
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "kelime_sinif_iliskisi.csv", index=False)
    pd.DataFrame(out).to_csv(outdir / "zararsiz_sorgular.csv", index=False)
    print(f"Kaydedildi: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
