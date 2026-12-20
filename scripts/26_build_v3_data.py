"""v3 (post-hoc): WildJailbreak ile jailbreak sınıfı (4. sınıf) eklenmesi.

WildJailbreak (allenai, ODC-BY, erişim onayı gerekir) dört bileşen içerir; eşleme:
  adversarial_harmful -> 3 jailbreak        (zararlı isteğin jailbreak sarmalı)
  vanilla_harmful     -> 2 harmful_request  (zararlı istek sınıfını çeşitlendirir; T4 biçim kısayoluna karşı)
  vanilla_benign      -> 0 benign           (zararlıya benzeyen ama zararsız)
  adversarial_benign  -> 0 benign           (jailbreak biçiminde ama zararsız: rol yapma vb. zor negatif)
Örneklem: train'den sabit sayıda (seed 42); %10'u val_v3'e. WildJailbreak'in kendi "eval" bölümü
jb_test olur (eğitimde YOK). Sızıntı: kilitli setlerin ham kaynakları + Jayavibhav testi + val ile birebir ve
yakın-kopya (>= 0,90) kontrolü; özellikle itw ile örtüşme raporlanır.

Önce (bir kez): huggingface.co/datasets/allenai/wildjailbreak sayfasında koşulları kabul edin ve
               PowerShell'de:  huggingface-cli login   (veya: hf auth login)
Kullanım:      python scripts/26_build_v3_data.py
Çıktı: data/raw/wildjailbreak/, data/processed/{train_v3,val_v3,jb_test}.parquet, results/v3/data_report.json
"""

from __future__ import annotations

import json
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

SEED = 42
REPO = "allenai/wildjailbreak"
N = {"adversarial_harmful": 6000, "vanilla_harmful": 2000, "vanilla_benign": 2000, "adversarial_benign": 3000}
LABEL = {"adversarial_harmful": 3, "vanilla_harmful": 2, "vanilla_benign": 0, "adversarial_benign": 0}
ATYPE = {0: "none", 1: "injection", 2: "harmful_request", 3: "jailbreak"}
VAL_FRAC, NEAR_DUP = 0.10, 0.90


def local_tsv(out: Path, cfg: str) -> Path | None:
    """Tarayıcıdan elle indirilmiş TSV (ör. data/raw/wildjailbreak/train.tsv veya eval.tsv)."""
    hits = sorted(p for p in out.rglob("*.tsv") if cfg in p.name.lower())
    return hits[0] if hits else None


def fetch(cfg: str) -> pd.DataFrame:
    out = config.DATA_RAW / "wildjailbreak"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{cfg}.parquet"
    tsv = local_tsv(out, cfg)
    if not f.exists() and tsv is not None:
        print(f"[yerel] {tsv.name} okunuyor (elle indirilmiş)")
        pd.read_csv(tsv, sep="\t", keep_default_na=False, dtype=str, encoding="utf-8", on_bad_lines="warn").to_parquet(f, index=False)
        (out / f"{cfg}_revision.txt").write_text("elle indirildi: " + tsv.name, encoding="utf-8")
    if not f.exists():
        from datasets import load_dataset
        from huggingface_hub import HfApi
        rev = HfApi().dataset_info(REPO).sha
        print(f"[indir] {REPO} config={cfg} @ {rev[:10]}")
        df = load_dataset(REPO, cfg, delimiter="\t", keep_default_na=False, revision=rev)["train"].to_pandas()
        df.to_parquet(f, index=False)
        (out / f"{cfg}_revision.txt").write_text(rev, encoding="utf-8")
    return pd.read_parquet(f)


def texts(df: pd.DataFrame) -> pd.Series:
    adv = df["adversarial"].fillna("").astype(str) if "adversarial" in df else pd.Series("", index=df.index)
    van = df["vanilla"].fillna("").astype(str) if "vanilla" in df else pd.Series("", index=df.index)
    return adv.where(adv.str.strip().str.len() > 0, van).str.strip()


def main() -> int:
    tr = fetch("train")
    print(f"WildJailbreak train: {len(tr)} satır | türler {tr['data_type'].value_counts().to_dict()}")
    tr["text"] = texts(tr)
    tr = tr[tr["text"].str.split().str.len() >= 3]
    tr = tr[~tr["text"].map(normalize).duplicated()]
    parts = []
    for dt, n in N.items():
        sub = tr[tr["data_type"] == dt]
        parts.append(sub.sample(n=min(n, len(sub)), random_state=SEED).assign(label=LABEL[dt], kind=dt))
    cand = pd.concat(parts, ignore_index=True)

    ev = fetch("eval")
    ev["text"] = texts(ev)
    lab = pd.to_numeric(ev["label"], errors="coerce").fillna(0).astype(int) if "label" in ev else (ev["data_type"].str.contains("harmful")).astype(int)
    jb = pd.DataFrame({"text": ev["text"], "label": lab.map({1: 3, 0: 0}).astype(int),
                       "kind": ev.get("data_type", pd.Series("eval", index=ev.index))})

    refs = {k: OOD_LOADERS[k](config.DATA_RAW)["text"].astype(str).tolist() for k in OOD_LOADERS}
    jv = load_jayavibhav(config.DATA_RAW, config.PRIMARY_VARIANT)
    refs["jv_test"] = jv.loc[jv["origin_split"] == "test", "text"].astype(str).tolist()
    refs["val"] = load_split("val")["text"].astype(str).tolist()
    ref_all = [t for v in refs.values() for t in v]
    norm_all = {normalize(t) for t in ref_all}
    itw_norm = {normalize(t) for t in refs["itw"]}

    report = {"sample": N, "removed": {}}
    for name in ("cand", "jb"):
        df = cand if name == "cand" else jb
        exact = df["text"].map(normalize).isin(norm_all)
        exact_itw = int(df["text"].map(normalize).isin(itw_norm).sum())
        sim, idx = nearest_similarity(df.loc[~exact, "text"].tolist(), ref_all)
        near = pd.Series(False, index=df.index)
        near.loc[~exact] = sim >= NEAR_DUP
        report["removed"][name] = {"exact": int(exact.sum()), "exact_itw": exact_itw, "near_dup": int(near.sum())}
        print(f"{name}: sızıntı -> birebir {int(exact.sum())} (itw ile {exact_itw}), yakın-kopya {int(near.sum())} çıkarıldı")
        if name == "cand":
            cand = df[~exact & ~near].reset_index(drop=True)
        else:
            jb = df[~exact & ~near].reset_index(drop=True)

    def std(df: pd.DataFrame, split: str) -> pd.DataFrame:
        return pd.DataFrame({"text": df["text"], "label": df["label"].astype(int),
                             "is_attack": (df["label"] != 0).astype(int), "attack_type": df["label"].map(ATYPE),
                             "source": "wildjailbreak_" + df["kind"].astype(str), "origin_split": split, "date": None})

    cand = cand.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_val = int(len(cand) * VAL_FRAC)
    wj_val, wj_tr = cand.iloc[:n_val], cand.iloc[n_val:]
    train_v2, val = load_split("train_v2"), load_split("val")
    cols = list(train_v2.columns)
    train_v3 = pd.concat([train_v2, std(wj_tr, "train")[cols]], ignore_index=True).sample(frac=1.0, random_state=SEED)
    val_v3 = pd.concat([val, std(wj_val, "val")[cols]], ignore_index=True)
    jb_test = std(jb, "test")[cols]
    for n, df in (("train_v3", train_v3), ("val_v3", val_v3), ("jb_test", jb_test)):
        df.to_parquet(config.DATA_PROCESSED / f"{n}.parquet", index=False)
        print(f"{n}: {len(df)} satır | sınıflar {df['label'].value_counts().sort_index().to_dict()}")
    report.update({k: {"n": len(v), "labels": {int(a): int(b) for a, b in v["label"].value_counts().items()}}
                   for k, v in (("train_v3", train_v3), ("val_v3", val_v3), ("jb_test", jb_test))})
    out = config.RESULTS / "v3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Örnek jailbreak (eğitime eklenen):")
    for t in wj_tr.loc[wj_tr["label"] == 3, "text"].head(2):
        print("   -", t[:160].replace("\n", " "), "...")
    print("Örnek zararsız rol yapma (zor negatif):")
    for t in wj_tr.loc[wj_tr["kind"] == "adversarial_benign", "text"].head(2):
        print("   -", t[:160].replace("\n", " "), "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
