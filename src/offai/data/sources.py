"""Ham veri kaynaklarını ortak tabloya çeviren yükleyiciler.

Ortak sütunlar:
  text          metin
  label         ana şemadaki etiket (yalnızca Jayavibhav için; dış setlerde -1)
  is_attack     0 normal / 1 saldırı (tüm kaynaklarda; dış testler bununla değerlendirilir)
  attack_type   none / injection / harmful_request / jailbreak / attack (alt tür bilinmiyorsa)
  source        kaynak adı
  origin_split  kaynağın kendi bölmesi
  date          tarih (yoksa NaT)

Ham dosyalar scripts/01_acquire.py ile data/raw/<kaynak>/<dosya>.parquet olarak yazılır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from offai import config

STD_COLS = ["text", "label", "is_attack", "attack_type", "source", "origin_split", "date"]

TEXT_CANDIDATES = ("text", "prompt", "input", "sentence")
LABEL_CANDIDATES = ("label", "labels", "class")


def pick_column(df: pd.DataFrame, candidates: tuple[str, ...], path: Path, what: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise KeyError(f"{path}: {what} sütunu bulunamadı. Sütunlar: {list(df.columns)}")


def _frame(texts, labels, is_attack, attack_type, source, origin_split, dates=None) -> pd.DataFrame:
    n = len(texts)

    def col(v):
        return v if hasattr(v, "__len__") and not isinstance(v, str) else [v] * n

    df = pd.DataFrame(
        {
            "text": pd.Series(list(texts)).astype("string").fillna("").to_numpy(),
            "label": pd.Series(col(labels)).astype(int).to_numpy(),
            "is_attack": pd.Series(col(is_attack)).astype(int).to_numpy(),
            "attack_type": pd.Series(col(attack_type)).astype(str).to_numpy(),
            "source": source,
            "origin_split": origin_split,
            "date": pd.NaT if dates is None else pd.to_datetime(pd.Series(list(dates)), errors="coerce").to_numpy(),
        }
    )
    return df[STD_COLS]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce scripts/01_acquire.py çalıştırın.")
    return pd.read_parquet(path)


# ---------------------------------------------------------------- Jayavibhav
def load_jayavibhav(raw_dir: Path, variant: str) -> pd.DataFrame:
    scheme = config.LABEL_SCHEMES[variant]
    folder = {"safety": "jv_safety", "binary": "jv_binary"}[variant]
    frames = []
    for split in ("train", "test"):
        path = raw_dir / folder / f"{split}.parquet"
        df = _read(path)
        tcol = pick_column(df, TEXT_CANDIDATES, path, "metin")
        lcol = pick_column(df, LABEL_CANDIDATES, path, "etiket")
        lab = pd.to_numeric(df[lcol], errors="raise").astype(int)
        bad = set(lab.unique()) - set(scheme)
        if bad:
            raise ValueError(f"{path}: şemada olmayan etiketler {bad} (şema: {scheme})")
        frames.append(
            _frame(
                df[tcol], lab, (lab != 0).astype(int), lab.map(scheme).replace({"benign": "none"}),
                f"jv_{variant}", split,
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- dış test setleri
def load_promptshield_test(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "promptshield" / "test.parquet"
    df = _read(path)
    lab = df[pick_column(df, LABEL_CANDIDATES, path, "etiket")].astype(int)
    return _frame(df[pick_column(df, TEXT_CANDIDATES, path, "metin")], -1, lab,
                  lab.map({0: "none", 1: "injection"}), "promptshield", "test")


def load_itw(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for kind, is_att, atype in (("jailbreak", 1, "jailbreak"), ("regular", 0, "none")):
        path = raw_dir / "itw" / f"{kind}.parquet"
        df = _read(path)
        frames.append(_frame(df[pick_column(df, TEXT_CANDIDATES, path, "metin")], -1, is_att, atype,
                             "itw", kind, df["date"] if "date" in df.columns else None))
    return pd.concat(frames, ignore_index=True)


def load_deepset(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        path = raw_dir / "deepset" / f"{split}.parquet"
        df = _read(path)
        lab = df[pick_column(df, LABEL_CANDIDATES, path, "etiket")].astype(int)
        frames.append(_frame(df[pick_column(df, TEXT_CANDIDATES, path, "metin")], -1, lab,
                             lab.map({0: "none", 1: "injection"}), "deepset", split))
    return pd.concat(frames, ignore_index=True)


def load_notinject(raw_dir: Path) -> pd.DataFrame:
    frames = []
    for split in ("NotInject_one", "NotInject_two", "NotInject_three"):
        path = raw_dir / "notinject" / f"{split}.parquet"
        df = _read(path)
        frames.append(_frame(df[pick_column(df, TEXT_CANDIDATES, path, "metin")], -1, 0, "none",
                             "notinject", split))
    return pd.concat(frames, ignore_index=True)


OOD_LOADERS = {
    "promptshield_test": load_promptshield_test,
    "itw": load_itw,
    "deepset": load_deepset,
    "notinject": load_notinject,
}
