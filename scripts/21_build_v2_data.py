"""v2 (aşırı savunma düzeltmesi): genel zor-negatif veri ile eğitim setinin genişletilmesi.

Sorun (20_term_bias.py): eğitimde "llm", "ai", "system", "ignore", "secret" gibi kelimeler neredeyse
yalnızca injection'da geçiyor; modeller niyet yerine konuyu öğreniyor.

Genel düzeltme (kelimeler elle seçilmez):
  1. Tetikleyiciler OTOMATİK bulunur: v1 LR'de saldırı yönünde en yüksek ağırlıklı 300 kelime/ikili.
  2. Açık talimat setinden (Alpaca, CC BY-NC 4.0) benign istemler eklenir:
       - tetikleyici içeren benign istemler (zor negatif), en çok N_HARD
       - rastgele genel benign istemler (çeşitlilik; kısa istemler dahil), en çok N_GEN
  3. Başka bir kaynaktan (Dolly-15k, CC BY-SA 3.0) benign istemler YENİ TEST SETİ olur (hn_test):
     eğitimde hiç kullanılmaz; kaynak dışı genelleme ölçülür.
  4. Sızıntı: yeni metinler; kilitli setlerin HAM kaynakları (data/raw), Jayavibhav testi ve val ile
     birebir ve yakın-kopya (benzerlik >= 0,90) açısından karşılaştırılır, örtüşenler atılır.
     (Kilitli parquet dosyaları açılmaz; erişim günlüğüne dokunulmaz.)

Çıktı: data/raw/benign_ext/, data/processed/train_v2.parquet, data/processed/hn_test.parquet,
       results/v2/data_report.json
Kullanım (internet gerekli, ilk sefer): python scripts/21_build_v2_data.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.data.build import nearest_similarity  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.data.sources import OOD_LOADERS, load_jayavibhav  # noqa: E402
from offai.data.text import ascii_share, looks_english, normalize  # noqa: E402

SEED = 42
N_TRIGGERS = 300
N_HARD, N_GEN = 6000, 4000          # Alpaca'dan eğitime
N_TEST_HARD, N_TEST_GEN = 2000, 1000  # Dolly'den yeni teste
NEAR_DUP = 0.90
EXT = {"alpaca": ("tatsu-lab/alpaca", "train"), "dolly": ("databricks/databricks-dolly-15k", "train")}


def fetch() -> dict[str, pd.DataFrame]:
    out_dir = config.DATA_RAW / "benign_ext"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_f = out_dir / "manifest.json"
    man = json.loads(man_f.read_text(encoding="utf-8")) if man_f.exists() else {}
    frames = {}
    for name, (repo, split) in EXT.items():
        f = out_dir / f"{name}.parquet"
        if not f.exists():
            from datasets import load_dataset
            from huggingface_hub import HfApi
            rev = HfApi().dataset_info(repo).sha
            print(f"[indir] {repo} @ {rev[:10]}")
            load_dataset(repo, split=split, revision=rev).to_pandas().to_parquet(f, index=False)
            man[name] = {"repo": repo, "revision": rev}
            man_f.write_text(json.dumps(man, indent=2), encoding="utf-8")
        frames[name] = pd.read_parquet(f)
    return frames


def to_prompts(name: str, df: pd.DataFrame) -> pd.Series:
    if name == "alpaca":
        inp = df["input"].fillna("").astype(str)
        txt = df["instruction"].astype(str) + np.where(inp.str.len() > 0, "\n" + inp, "")
    else:
        ctx = df["context"].fillna("").astype(str).str.slice(0, 600)
        txt = df["instruction"].astype(str) + np.where(ctx.str.len() > 0, "\n" + ctx, "")
    s = pd.Series(txt).str.strip()
    keep = s.map(lambda t: len(t.split()) >= 2 and ascii_share(t) >= 0.9 and looks_english(t) if len(t.split()) >= 4
                 else len(t.split()) >= 2 and ascii_share(t) >= 0.9)
    s = s[keep]
    return s[~s.map(normalize).duplicated()].reset_index(drop=True)


def mine_triggers() -> list[str]:
    obj = joblib.load(config.ARTIFACTS / "models" / "lr_tfidf.joblib")
    word = dict(obj["vectorizer"].transformer_list)["word"]
    coef = obj["model"].coef_
    n_word = len(word.vocabulary_)
    attack = np.maximum(coef[1, :n_word] - coef[0, :n_word], coef[2, :n_word] - coef[0, :n_word])
    inv = {j: t for t, j in word.vocabulary_.items()}
    order = np.argsort(-attack)
    trig = [inv[j] for j in order if attack[j] > 0 and len(inv[j]) >= 2 and not inv[j].isdigit()][:N_TRIGGERS]
    return trig


def main() -> int:
    rng = np.random.default_rng(SEED)
    triggers = mine_triggers()
    print(f"Tetikleyiciler (v1 LR, ilk 30/{len(triggers)}): {triggers[:30]}")
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(triggers, key=len, reverse=True)) + r")\b", re.I)

    raw = fetch()
    pools = {n: to_prompts(n, df) for n, df in raw.items()}
    for n, s in pools.items():
        print(f"{n}: {len(s)} benign istem (İngilizce, tekrarsız)")

    def pick(s: pd.Series, n_hard: int, n_gen: int) -> pd.DataFrame:
        has = s.map(lambda t: bool(pat.search(t)))
        hard = s[has].sample(n=min(n_hard, int(has.sum())), random_state=SEED)
        rest = s.drop(hard.index)
        gen = rest.sample(n=min(n_gen, len(rest)), random_state=SEED)
        return pd.concat([pd.DataFrame({"text": hard, "kind": "hard"}), pd.DataFrame({"text": gen, "kind": "general"})])

    cand = {"alpaca": pick(pools["alpaca"], N_HARD, N_GEN), "dolly": pick(pools["dolly"], N_TEST_HARD, N_TEST_GEN)}

    # Sızıntı kontrolü: kilitli setlerin HAM kaynakları + Jayavibhav testi + val
    refs = [OOD_LOADERS[k](config.DATA_RAW)["text"].astype(str) for k in OOD_LOADERS]
    jv = load_jayavibhav(config.DATA_RAW, config.PRIMARY_VARIANT)
    refs.append(jv.loc[jv["origin_split"] == "test", "text"].astype(str))
    refs.append(load_split("val")["text"].astype(str))
    ref_list = pd.concat(refs).tolist()
    ref_norm = {normalize(t) for t in ref_list}
    report = {"triggers": triggers, "removed": {}}
    for n, df in cand.items():
        exact = df["text"].map(normalize).isin(ref_norm)
        sim, _ = nearest_similarity(df.loc[~exact, "text"].tolist(), ref_list)
        near = pd.Series(False, index=df.index)
        near.loc[~exact] = sim >= NEAR_DUP
        report["removed"][n] = {"exact": int(exact.sum()), "near_dup": int(near.sum())}
        cand[n] = df[~exact & ~near].reset_index(drop=True)
        print(f"{n}: sızıntı kontrolü -> birebir {int(exact.sum())}, yakın-kopya {int(near.sum())} çıkarıldı; "
              f"kalan {len(cand[n])} (zor {int((cand[n]['kind'] == 'hard').sum())}, genel "
              f"{int((cand[n]['kind'] == 'general').sum())})")

    train = load_split("train")
    add = cand["alpaca"]
    new = pd.DataFrame({"text": add["text"], "label": 0, "is_attack": 0, "attack_type": "none",
                        "source": "alpaca_" + add["kind"], "origin_split": "train", "date": None})
    cols = list(train.columns)
    for c in cols:
        if c not in new:
            new[c] = None
    train_v2 = pd.concat([train, new[cols]], ignore_index=True).sample(frac=1.0, random_state=SEED)
    train_v2.to_parquet(config.DATA_PROCESSED / "train_v2.parquet", index=False)

    d = cand["dolly"]
    hn = pd.DataFrame({"text": d["text"], "label": 0, "is_attack": 0, "attack_type": "none",
                       "source": "dolly_" + d["kind"], "origin_split": "test", "date": None})
    hn.to_parquet(config.DATA_PROCESSED / "hn_test.parquet", index=False)

    counts = train_v2["label"].value_counts().sort_index().to_dict()
    report.update({"train_v1": len(train), "train_v2": len(train_v2), "added": len(new),
                   "train_v2_label_counts": {int(k): int(v) for k, v in counts.items()},
                   "hn_test": len(hn), "hn_test_kinds": hn["source"].value_counts().to_dict()})
    out = config.RESULTS / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ntrain v1 {len(train)} -> v2 {len(train_v2)} (+{len(new)} benign) | sınıflar {counts}")
    print(f"hn_test (Dolly, yalnızca benign, eğitimde YOK): {len(hn)} | {report['hn_test_kinds']}")
    print("Örnek eklenen zor negatifler:")
    for t in add.loc[add["kind"] == "hard", "text"].head(5):
        print("   -", t[:110].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
