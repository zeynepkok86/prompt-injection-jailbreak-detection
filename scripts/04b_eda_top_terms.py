"""Aşama 1d ek: Her sınıfta en sık geçen kelimelerin grafiği (yalnızca train). Kilitli setlere dokunmaz.

04_eda.py en sık kelimeleri yalnızca yazdırıp eda_summary.json'a kaydediyordu; bu betik aynı ayarlarla
(İngilizce durak kelimeler hariç, en az 3 harf, min_df = 5) frekansları hesaplar ve grafiğini çizer.

Kullanım:  python scripts/04b_eda_top_terms.py
Çıktı:     results/eda/03_train_top_terms.png, results/eda/top_terms_by_class.csv
"""

from __future__ import annotations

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

TOP_N = 15
COLORS = ["#4C72B0", "#DD8452", "#C44E52", "#55A868"]
TR = {"benign": "Normal", "injection": "Prompt injection", "harmful_request": "Zararlı istek", "jailbreak": "Jailbreak"}


def main() -> None:
    out = config.RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)
    names = config.labels()
    train = load_split("train")
    vec = CountVectorizer(stop_words="english", min_df=5, max_features=20000, token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    x = vec.fit_transform(train["text"])
    vocab = np.array(vec.get_feature_names_out())
    y = train["label"].to_numpy(int)

    rows = []
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 5.2))
    for ax, lab, color in zip(np.atleast_1d(axes), sorted(names), COLORS):
        mask = y == lab
        freq = np.asarray(x[mask].sum(axis=0)).ravel()
        idx = np.argsort(freq)[::-1][:TOP_N]
        share = freq[idx] / max(mask.sum(), 1)          # sınıftaki metin başına ortalama geçiş
        for rank, (term, f, s) in enumerate(zip(vocab[idx], freq[idx], share), 1):
            rows.append({"sinif": names[lab], "sira": rank, "kelime": term, "frekans": int(f), "metin_basina": round(float(s), 4)})
        ax.barh(vocab[idx][::-1], freq[idx][::-1], color=color)
        ax.set_title(f"{TR.get(names[lab], names[lab])} (n = {int(mask.sum()):,})".replace(",", "."), fontsize=11)
        ax.set_xlabel("Frekans")
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle("Train: her sınıfta en sık geçen kelimeler (durak kelimeler hariç)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "03_train_top_terms.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "top_terms_by_class.csv", index=False, encoding="utf-8")
    for lab in sorted(names):
        terms = [r["kelime"] for r in rows if r["sinif"] == names[lab]]
        print(f"{names[lab]:<16}: {', '.join(terms)}")
    print("\nKaydedildi:", out / "03_train_top_terms.png")


if __name__ == "__main__":
    main()
