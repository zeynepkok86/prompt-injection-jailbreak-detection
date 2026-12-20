"""Aşama 2b: Val üzerinde hata analizi. Kilitli setlere dokunmaz.

Kullanım:
  python scripts/06_error_analysis.py                 # val Macro-F1 ortalaması en yüksek model (kısayol hariç)
  python scripts/06_error_analysis.py --model lr

Çıktılar:
  results/classical/error_analysis/summary.json        hata sayıları, uzunluğa göre hata oranı, LR'nin ayırt edici terimleri
  results/classical/error_analysis/confusion_<model>.png
  data/interim/errors/<model>_val_errors.csv           yanlış sınıflanan val örnekleri (ham metin, paylaşmayın)
"""

from __future__ import annotations

import argparse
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

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.features.text_features import fit_tfidf  # noqa: E402
from offai.models import classical as cm  # noqa: E402

RES = config.RESULTS / "classical"


def lr_top_terms(train: pd.DataFrame, names: dict[int, str], k: int = 25) -> dict[str, list[str]]:
    vec, x = fit_tfidf(train["text"])
    model = cm.fit("lr", cm.build("lr", config.SEEDS[0]), x, train["label"].to_numpy(int))
    feats = np.array(vec.get_feature_names_out())
    out = {}
    for row, cls in enumerate(model.classes_):
        top = np.argsort(model.coef_[row])[::-1][:k]
        out[names[int(cls)]] = [f.replace("word__", "w:").replace("char__", "c:") for f in feats[top]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, choices=cm.MODEL_NAMES)
    args = ap.parse_args()

    names = config.labels()
    summary = pd.read_csv(RES / "val_summary.csv")
    model = args.model or summary[summary["model"] != "shortcut"].sort_values("macro_f1_mean").iloc[-1]["model"]
    seed = config.SEEDS[0]
    proba = np.load(RES / "preds" / f"{model}_s{seed}.npy")
    val = load_split("val").reset_index(drop=True)
    y = val["label"].to_numpy(int)
    if not np.array_equal(y, np.load(RES / "preds" / "y_val.npy")):
        sys.exit("DUR: val etiketleri kayıtlı tahminlerle eşleşmiyor. 05_train_classical.py'yi yeniden çalıştırın.")
    pred = proba.argmax(1)

    out = RES / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    # 1) Hatalı örnekler
    err = val.assign(true=val["label"].map(names), pred=pd.Series(pred).map(names),
                     p_benign=proba[:, 0], p_max=proba.max(1))[pred != y]
    err_dir = config.DATA_INTERIM / "errors"
    err_dir.mkdir(parents=True, exist_ok=True)
    err[["true", "pred", "p_benign", "p_max", "text"]].sort_values(["true", "pred", "p_max"], ascending=[True, True, False]) \
        .to_csv(err_dir / f"{model}_val_errors.csv", index=False, encoding="utf-8-sig")

    # 2) Uzunluğa göre hata oranı
    chars = val["text"].str.len()
    buckets = pd.cut(chars, [0, 100, 200, 400, 800, 10**9], labels=["≤100", "101-200", "201-400", "401-800", ">800"])
    by_len = pd.DataFrame({"bucket": buckets, "wrong": pred != y, "true": val["label"].map(names)}) \
        .groupby(["bucket", "true"], observed=True)["wrong"].agg(["mean", "size"]).reset_index()

    # 3) Confusion matrix grafiği
    k = len(names)
    cmat = np.zeros((k, k), int)
    np.add.at(cmat, (y, pred), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cmat, cmap="Blues")
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{cmat[i, j]}", ha="center", va="center",
                    color="white" if cmat[i, j] > cmat.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(k), [names[i] for i in range(k)], rotation=20)
    ax.set_yticks(range(k), [names[i] for i in range(k)])
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(f"{model} (seed {seed}) — val")
    fig.tight_layout()
    fig.savefig(out / f"confusion_{model}.png", dpi=150)
    plt.close(fig)

    # 4) Ayırt edici terimler (LR katsayıları; açıklanabilirlik için)
    print("LR ayırt edici terimleri hesaplanıyor (LR train'de bir kez eğitiliyor)...")
    terms = lr_top_terms(load_split("train"), names)

    pairs = pd.crosstab(pd.Series(y).map(names), pd.Series(pred).map(names))
    result = {
        "model": model, "seed": seed, "n_val": int(len(y)), "n_errors": int((pred != y).sum()),
        "confusion": {r: {c: int(pairs.loc[r, c]) for c in pairs.columns} for r in pairs.index},
        "error_rate_by_length": by_len.to_dict(orient="records"),
        "lr_top_terms": terms,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"\nModel: {model} (seed {seed}) | val hata: {result['n_errors']} / {result['n_val']}")
    print("\nGerçek (satır) x tahmin (sütun):")
    print(pairs.to_string())
    print("\nUzunluğa göre hata oranı:")
    print(by_len.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nLR'nin en ayırt edici terimleri (w: kelime, c: karakter n-gram):")
    for cls, t in terms.items():
        print(f"  {cls:<16}: {', '.join(t[:15])}")
    print(f"\nKaydedildi: {out}\nHatalı örnekler: {err_dir / f'{model}_val_errors.csv'}")


if __name__ == "__main__":
    main()
