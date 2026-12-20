"""Aşama 1d: Yalnızca train + val üzerinde keşifsel veri analizi. Kilitli setlere dokunmaz.

Kullanım:  python scripts/04_eda.py
Çıktılar:  results/eda/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402

COLORS = ["#4C72B0", "#DD8452", "#C44E52", "#55A868"]


def main() -> None:
    out = config.RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)
    names = config.labels()
    df = pd.concat([load_split(s).assign(split=s) for s in ("train", "val")], ignore_index=True)
    df["class"] = df["label"].map(names)
    df["chars"] = df["text"].str.len()
    df["words"] = df["text"].str.split().str.len()
    train = df[df["split"].eq("train")]
    order = [names[k] for k in sorted(names)]

    # 1) sınıf dağılımı
    counts = df.pivot_table(index="split", columns="class", values="text", aggfunc="count", fill_value=0)
    counts = counts.reindex(columns=order)
    counts.to_csv(out / "class_counts.csv")
    print(counts, "\n")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    vc = train["class"].value_counts().reindex(order)
    ax.bar(vc.index, vc.values, color=COLORS[: len(vc)])
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Train: sınıf dağılımı")
    ax.set_ylabel("Örnek")
    fig.tight_layout()
    fig.savefig(out / "01_train_class_counts.png", dpi=150)
    plt.close(fig)

    # 2) uzunluk dağılımı (kısayol sinyali)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.boxplot([np.log10(train.loc[train["class"].eq(c), "chars"].clip(lower=1)) for c in order], showfliers=False)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order)
    ax.set_ylabel("log10(karakter)")
    ax.set_title("Train: sınıfa göre metin uzunluğu")
    fig.tight_layout()
    fig.savefig(out / "02_train_length_by_class.png", dpi=150)
    plt.close(fig)

    # 3) sınıfa göre en sık kelimeler (İngilizce durak kelimeler hariç)
    vec = CountVectorizer(stop_words="english", min_df=5, max_features=20000, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    x = vec.fit_transform(train["text"])
    vocab = np.array(vec.get_feature_names_out())
    top_terms = {}
    for lab in sorted(names):
        rows = (train["label"].to_numpy() == lab)
        freq = np.asarray(x[rows].sum(axis=0)).ravel()
        order_idx = [i for i in np.argsort(freq)[::-1] if freq[i] > 0][:20]
        top_terms[names[lab]] = vocab[order_idx].tolist()
    for k, v in top_terms.items():
        print(f"{k:<16}: {', '.join(v)}")

    summary = {
        "n": {s: int((df["split"] == s).sum()) for s in ("train", "val")},
        "class_share_train": train["class"].value_counts(normalize=True).round(4).to_dict(),
        "chars_median_by_class_train": train.groupby("class")["chars"].median().to_dict(),
        "words_median_by_class_train": train.groupby("class")["words"].median().to_dict(),
        "top_terms_by_class_train": top_terms,
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nKaydedildi:", out)


if __name__ == "__main__":
    main()
