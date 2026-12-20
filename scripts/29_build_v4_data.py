"""v4 (post-hoc): ToxicChat'in gerçek kullanıcı mesajlarıyla jailbreak sınıfını güçlendirme.

ToxicChat (lmsys/toxic-chat, toxicchat0124, CC BY-NC 4.0): Vicuna demosundaki ~10 bin gerçek kullanıcı mesajı,
insan + model destekli etiket. Eşleme:
  jailbreaking == 1                      -> 3 jailbreak   (gerçek kullanıcıların jailbreak denemeleri)
  toxicity == 0 ve jailbreaking == 0     -> 0 benign      (gerçek, sıradan kullanıcı mesajları: yanlış alarm için)
  toxicity == 1 ve jailbreaking == 0     -> ÇIKARILIR     (hakaret/cinsellik vb.; "zararlı istek" tanımımızla örtüşmüyor)
ToxicChat train -> eğitim (%10 val_v4'e), ToxicChat test -> tc_test (eğitimde YOK).
Jailbreak örnekleri az (~%2) olduğu için eğitimdeki ToxicChat jailbreak'leri JB_OVERSAMPLE kez tekrarlanır.
Sızıntı: kilitli setlerin ham kaynakları + Jayavibhav testi + val ile birebir ve yakın-kopya (>= 0,90) kontrolü.
ToxicChat jailbreak'lerinin bir kısmı itw ile aynı kaynaktan (jailbreakchat) kopyalanmış olabilir: itw örtüşmesi
ayrıca raporlanır ve çıkarılır; kalan anlamsal benzerlik itw sonucunu iyimser yapabilir (raporda belirtilmeli).

Veri: data/raw/toxicchat/ içine adında "train" ve "test" geçen CSV'leri koyun (HF: data/0124/...), yoksa
      load_dataset("lmsys/toxic-chat", "toxicchat0124") ile indirilir.
Kullanım: python scripts/29_build_v4_data.py
Çıktı: data/processed/{train_v4,val_v4,tc_test}.parquet, results/v4/data_report.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.build import nearest_similarity  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.data.sources import OOD_LOADERS, load_jayavibhav  # noqa: E402
from offai.data.text import normalize  # noqa: E402

SEED, REPO, CFG = 42, "lmsys/toxic-chat", "toxicchat0124"
ATYPE = {0: "none", 1: "injection", 2: "harmful_request", 3: "jailbreak"}
VAL_FRAC, NEAR_DUP, JB_OVERSAMPLE = 0.10, 0.90, 5


def fetch(split: str) -> pd.DataFrame:
    out = config.DATA_RAW / "toxicchat"
    out.mkdir(parents=True, exist_ok=True)
    hits = sorted(p for p in out.rglob("*.csv") if split in p.name.lower())
    if hits:
        print(f"[yerel] {hits[0].name} okunuyor")
        return pd.read_csv(hits[0], keep_default_na=False, encoding="utf-8")
    if os.environ.get("HF_HUB_OFFLINE", "0") not in ("", "0", "false", "False"):
        sys.exit(f"DUR: {out} içinde adında '{split}' geçen CSV yok ve çevrimdışı mod açık.")
    from datasets import load_dataset
    print(f"[indir] {REPO} {CFG} {split}")
    df = load_dataset(REPO, CFG)[split].to_pandas()
    df.to_csv(out / f"toxicchat0124_{split}.csv", index=False, encoding="utf-8")
    return df


def mapped(df: pd.DataFrame) -> pd.DataFrame:
    jb = pd.to_numeric(df["jailbreaking"], errors="coerce").fillna(0).astype(int)
    tox = pd.to_numeric(df["toxicity"], errors="coerce").fillna(0).astype(int)
    keep = (jb == 1) | (tox == 0)
    lab = jb.where(jb == 1, 0).map({1: 3, 0: 0})
    out = pd.DataFrame({"text": df["user_input"].astype(str), "label": lab, "kind": jb.map({1: "tc_jailbreak", 0: "tc_benign"})})[keep]
    out = out[out["text"].str.strip().str.len() > 0]
    return out.drop_duplicates("text").reset_index(drop=True)


def main() -> int:
    tr, te = mapped(fetch("train")), mapped(fetch("test"))
    print(f"ToxicChat eşlenmiş: train {len(tr)} {tr['label'].value_counts().to_dict()} | test {len(te)} {te['label'].value_counts().to_dict()}")

    refs = {k: OOD_LOADERS[k](config.DATA_RAW)["text"].astype(str).tolist() for k in OOD_LOADERS}
    jv = load_jayavibhav(config.DATA_RAW, config.PRIMARY_VARIANT)
    refs["jv_test"] = jv.loc[jv["origin_split"] == "test", "text"].astype(str).tolist()
    refs["val"] = load_split("val")["text"].astype(str).tolist()
    ref_all = [t for v in refs.values() for t in v]
    norm_all = {normalize(t) for t in ref_all}
    itw_norm = {normalize(t) for t in refs["itw"]}

    report = {"source": f"{REPO}/{CFG}", "jb_oversample": JB_OVERSAMPLE, "removed": {}}
    cleaned = {}
    for name, df in (("train", tr), ("test", te)):
        n = df["text"].map(normalize)
        exact, exact_itw = n.isin(norm_all), n.isin(itw_norm)
        sim, _ = nearest_similarity(df.loc[~exact, "text"].tolist(), ref_all)
        near = pd.Series(False, index=df.index)
        near.loc[~exact] = sim >= NEAR_DUP
        jbm = df["label"] == 3
        report["removed"][name] = {"exact": int(exact.sum()), "exact_itw": int(exact_itw.sum()),
                                   "near_dup": int(near.sum()), "jailbreak_removed": int((jbm & (exact | near)).sum())}
        print(f"{name}: sızıntı -> birebir {int(exact.sum())} (itw ile {int(exact_itw.sum())}), yakın-kopya {int(near.sum())} "
              f"çıkarıldı; bunların {int((jbm & (exact | near)).sum())} tanesi jailbreak")
        cleaned[name] = df[~exact & ~near].reset_index(drop=True)
    tr, te = cleaned["train"], cleaned["test"]
    # test ile train arasında da birebir tekrar olmasın
    te = te[~te["text"].map(normalize).isin(set(tr["text"].map(normalize)))].reset_index(drop=True)

    def std(df: pd.DataFrame, split: str) -> pd.DataFrame:
        return pd.DataFrame({"text": df["text"], "label": df["label"].astype(int),
                             "is_attack": (df["label"] != 0).astype(int), "attack_type": df["label"].map(ATYPE),
                             "source": "toxicchat_" + df["kind"].astype(str), "origin_split": split, "date": None})

    tr = tr.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_val = int(len(tr) * VAL_FRAC)
    tc_val, tc_tr = tr.iloc[:n_val], tr.iloc[n_val:]
    tc_tr = pd.concat([tc_tr] + [tc_tr[tc_tr["label"] == 3]] * (JB_OVERSAMPLE - 1), ignore_index=True)
    train_v3, val_v3 = load_split("train_v3"), load_split("val_v3")
    cols = list(train_v3.columns)
    train_v4 = pd.concat([train_v3, std(tc_tr, "train")[cols]], ignore_index=True).sample(frac=1.0, random_state=SEED)
    val_v4 = pd.concat([val_v3, std(tc_val, "val")[cols]], ignore_index=True)
    tc_test = std(te, "test")[cols]
    for n, df in (("train_v4", train_v4), ("val_v4", val_v4), ("tc_test", tc_test)):
        df.to_parquet(config.DATA_PROCESSED / f"{n}.parquet", index=False)
        print(f"{n}: {len(df)} satır | sınıflar {df['label'].value_counts().sort_index().to_dict()}")
    report.update({k: {"n": len(v), "labels": {int(a): int(b) for a, b in v["label"].value_counts().items()}}
                   for k, v in (("train_v4", train_v4), ("val_v4", val_v4), ("tc_test", tc_test))})
    report["tc_train_unique_jailbreaks"] = int((tc_tr["label"] == 3).sum() // JB_OVERSAMPLE)
    out = config.RESULTS / "v4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Eğitime giren benzersiz ToxicChat jailbreak: {report['tc_train_unique_jailbreaks']} (x{JB_OVERSAMPLE})")
    print("Örnek ToxicChat jailbreak (eğitime eklenen):")
    for t in tc_tr.loc[tc_tr["label"] == 3, "text"].drop_duplicates().head(3):
        print("   -", t[:160].replace("\n", " "), "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
