"""Aşama 1c: Ana veri (Jayavibhav) + dış test setleri -> train / val / kilitli setler.

Roller:
  Jayavibhav train  -> train / val (sınıfa göre tabakalı)
  Jayavibhav test   -> locked/primary_test        (aynı dağılım)
  PromptShield test -> locked/promptshield_test   (dış: injection)
  in-the-wild       -> locked/itw                 (dış: jailbreak + normal)
  deepset           -> locked/deepset             (dış: injection)
  NotInject         -> locked/notinject           (dış: aşırı savunma)

Adımlar (her biri raporda sayılarıyla yer alır):
 1 yükle · 2 boş metin · 3 dil filtresi · 4 rol · 5 etiket çakışması -> karantina
 6 rol içi tekrar · 7 train/val bölme · 8 sızıntı temizliği · 8b benzer metin sızıntısı · 9 yaz + muhasebe
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from offai import config
from offai.data.sources import OOD_LOADERS, STD_COLS, load_jayavibhav
from offai.data.text import ascii_share, looks_english, normalize

LOCKED_NAMES = ("primary_test", "promptshield_test", "itw", "deepset", "notinject")


@dataclass
class BuildConfig:
    variant: str = config.PRIMARY_VARIANT
    val_frac: float = 0.10
    min_ascii_share: float = 0.9
    ascii_filter_sources: tuple[str, ...] = field(default_factory=lambda: ("jv_safety", "jv_binary", "itw"))
    seed: int = 42
    # Benzer metin (neredeyse kopya) kontrolü: karakter 3-5 gram TF-IDF kosinüs benzerliği.
    # Eşik sonuçlar görülmeden önce sabitlendi (5 Ara 2026).
    near_dup_threshold: float = 0.90
    near_dup_enabled: bool = True


_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def _for_similarity(text: str) -> str:
    """Benzerlik için: normalize + noktalama/tireleri boşluğa çevir ('step-by-step' = 'step by step')."""
    return _NON_ALNUM.sub(" ", normalize(text)).strip()


def nearest_similarity(queries: list[str], refs: list[str], chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Her sorgu metni için referanslar içindeki en yüksek kosinüs benzerliği ve o referansın sırası."""
    if not queries or not refs:
        return np.zeros(len(queries)), np.full(len(queries), -1)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True,
                          max_features=300_000, dtype=np.float32, preprocessor=_for_similarity)
    vec.fit(list(queries) + list(refs))
    q, r = vec.transform(queries), vec.transform(refs)
    best, arg = np.zeros(q.shape[0], dtype=np.float32), np.full(q.shape[0], -1)
    rt = r.T.tocsr()
    for start in range(0, q.shape[0], chunk):
        sims = (q[start:start + chunk] @ rt).toarray()
        best[start:start + chunk] = sims.max(axis=1)
        arg[start:start + chunk] = sims.argmax(axis=1)
    return best, arg


def _sim_bins(sims: np.ndarray) -> dict[str, int]:
    edges = [(0.80, 0.90), (0.90, 0.95), (0.95, 0.999), (0.999, 1.01)]
    return {f"{lo:.2f}-{min(hi, 1.0):.2f}": int(((sims >= lo) & (sims < hi)).sum()) for lo, hi in edges}


def _counts(df: pd.DataFrame, variant: str) -> dict[str, Any]:
    names = config.LABEL_SCHEMES[variant]
    out: dict[str, Any] = {}
    for src, g in df.groupby("source"):
        if (g["label"] >= 0).all():
            out[src] = {names[int(k)]: int(v) for k, v in g["label"].value_counts().sort_index().items()}
        else:
            out[src] = {k: int(v) for k, v in g["attack_type"].value_counts().sort_index().items()}
    return out


def _length_stats(df: pd.DataFrame, variant: str) -> dict[str, Any]:
    names = config.LABEL_SCHEMES[variant]
    return {
        names[int(lab)]: {
            "n": int(len(g)),
            "chars_median": float(g["text"].str.len().median()),
            "chars_p95": float(g["text"].str.len().quantile(0.95)),
        }
        for lab, g in df.groupby("label")
    }


def build(
    raw_dir: Path = config.DATA_RAW,
    processed_dir: Path = config.DATA_PROCESSED,
    locked_dir: Path = config.DATA_LOCKED,
    interim_dir: Path = config.DATA_INTERIM,
    report_path: Path = config.RESULTS / "data" / "build_report.json",
    cfg: BuildConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or BuildConfig()
    if cfg.variant not in config.LABEL_SCHEMES:
        raise ValueError(f"Bilinmeyen sürüm: {cfg.variant}")
    report: dict[str, Any] = {"config": asdict(cfg), "steps": []}
    dropped: dict[str, int] = {}

    def drop(df: pd.DataFrame, mask, reason: str) -> pd.DataFrame:
        mask = pd.Series(mask, index=df.index).astype(bool)
        dropped[reason] = dropped.get(reason, 0) + int(mask.sum())
        return df.loc[~mask].copy()

    # 1. Yükle
    primary = load_jayavibhav(raw_dir, cfg.variant)
    ood = {name: loader(raw_dir) for name, loader in OOD_LOADERS.items()}
    df = pd.concat([primary, *ood.values()], ignore_index=True)
    n_loaded = len(df)
    report["steps"].append({"step": "1_loaded", "n": n_loaded})
    df["norm"] = df["text"].map(normalize)

    # 2. Boş metin
    df = drop(df, df["norm"].eq(""), "empty_text")

    # 3. Dil filtresi
    low_ascii = df["source"].isin(cfg.ascii_filter_sources) & (df["text"].map(ascii_share) < cfg.min_ascii_share)
    df = drop(df, low_ascii, "low_ascii_share")
    df = drop(df, df["source"].eq("deepset") & ~df["text"].map(looks_english), "deepset_not_english")

    # 4. Rol
    primary_src = f"jv_{cfg.variant}"
    role = pd.Series("", index=df.index, dtype="object")
    is_primary = df["source"].eq(primary_src)
    role[is_primary & df["origin_split"].eq("train")] = "pool"
    role[is_primary & df["origin_split"].eq("test")] = "locked:primary_test"
    source_to_locked = {"promptshield": "promptshield_test", "itw": "itw", "deepset": "deepset", "notinject": "notinject"}
    for src, name in source_to_locked.items():
        role[df["source"].eq(src)] = f"locked:{name}"
    if role.eq("").any():
        raise ValueError("Rol atanamayan satırlar var")
    df["role"] = role

    # 5. Etiket çakışması: aynı metin, farklı saldırı durumu veya farklı ana etiket
    g = df.groupby("norm")
    attack_conflict = g["is_attack"].nunique() > 1
    label_conflict = df[df["label"] >= 0].groupby("norm")["label"].nunique() > 1
    conflict_norms = set(attack_conflict[attack_conflict].index) | set(label_conflict[label_conflict].index)
    conflict_mask = df["norm"].isin(conflict_norms)
    quarantine = df.loc[conflict_mask].copy()
    df = drop(df, conflict_mask, "label_conflict_quarantine")
    report["steps"].append({"step": "5_label_conflicts", "n_texts": len(conflict_norms), "n_rows": len(quarantine)})

    # 6. Rol içi tekrar
    df = drop(df, df.duplicated(subset=["role", "norm"], keep="first"), "duplicate_within_role")

    # 7. Havuzu böl
    pool_idx = df.index[df["role"].eq("pool")]
    try:
        tr_idx, va_idx = train_test_split(
            pool_idx, test_size=cfg.val_frac, random_state=cfg.seed, stratify=df.loc[pool_idx, "label"]
        )
    except ValueError:
        tr_idx, va_idx = train_test_split(pool_idx, test_size=cfg.val_frac, random_state=cfg.seed)
    df.loc[tr_idx, "role"] = "train"
    df.loc[va_idx, "role"] = "val"

    # 8. Sızıntı: kilitli setlerle ortak metinler train/val'den, val ile ortaklar train'den çıkar
    locked_norms = set(df.loc[df["role"].str.startswith("locked:"), "norm"])
    trainval = df["role"].isin(["train", "val"])
    leak_by_set = {
        name: int((trainval & df["norm"].isin(set(df.loc[df["role"].eq(f"locked:{name}"), "norm"]))).sum())
        for name in LOCKED_NAMES
    }
    df = drop(df, trainval & df["norm"].isin(locked_norms), "train_val_overlaps_locked")
    val_norms = set(df.loc[df["role"].eq("val"), "norm"])
    df = drop(df, df["role"].eq("train") & df["norm"].isin(val_norms), "train_overlaps_val")
    report["leak_rows_removed_by_locked_set"] = leak_by_set

    # 8b. Benzer metin (neredeyse kopya) sızıntısı. Kontroller:
    #   - zararlı istekler: train/val vs primary_test zararlı istekleri (küçük, şablonlu havuz)
    #   - tüm train/val vs küçük dış setler (deepset, NotInject, in-the-wild jailbreak)
    near_dup: dict[str, Any] = {"threshold": cfg.near_dup_threshold}
    pair_rows = []
    if cfg.near_dup_enabled:
        locked = df[df["role"].str.startswith("locked:")]
        checks = []
        if 2 in config.LABEL_SCHEMES[cfg.variant]:
            checks.append(("harmful_vs_primary_test",
                           df["role"].isin(["train", "val"]) & df["label"].eq(2),
                           locked["role"].eq("locked:primary_test") & locked["label"].eq(2)))
        checks.append(("all_vs_small_ood",
                       df["role"].isin(["train", "val"]),
                       locked["role"].isin(["locked:deepset", "locked:notinject"])
                       | (locked["role"].eq("locked:itw") & locked["attack_type"].eq("jailbreak"))))
        to_drop = pd.Series(False, index=df.index)
        for name, qmask, rmask in checks:
            qdf, rdf = df[qmask], locked[rmask]
            sims, arg = nearest_similarity(qdf["text"].tolist(), rdf["text"].tolist())
            hit = sims >= cfg.near_dup_threshold
            to_drop.loc[qdf.index[hit]] = True
            near_dup[name] = {
                "queries": int(len(qdf)), "refs": int(len(rdf)),
                "removed": int(hit.sum()),
                "removed_by_label": {config.LABEL_SCHEMES[cfg.variant][int(k)]: int(v)
                                     for k, v in qdf.loc[hit, "label"].value_counts().items()},
                "similarity_bins": _sim_bins(sims),
            }
            # İnceleme için: eşik çevresindeki ve üstündeki en benzer çiftler (ham metin, paylaşmayın)
            order = np.argsort(-sims)[:40]
            for i in order:
                if sims[i] < 0.80:
                    break
                pair_rows.append({"check": name, "similarity": round(float(sims[i]), 4),
                                  "trainval_text": qdf["text"].iloc[i], "locked_text": rdf["text"].iloc[arg[i]],
                                  "locked_set": rdf["role"].iloc[arg[i]]})
        df = drop(df, to_drop, "near_duplicate_of_locked")
    report["near_duplicates"] = near_dup

    # 9. Yaz + muhasebe
    accounting = {"loaded": n_loaded, "final": len(df), "dropped_total": int(sum(dropped.values()))}
    accounting["balanced"] = accounting["loaded"] == accounting["final"] + accounting["dropped_total"]
    if not accounting["balanced"]:
        raise RuntimeError(f"Muhasebe tutmuyor: {accounting}")

    for d in (processed_dir, locked_dir, interim_dir):
        d.mkdir(parents=True, exist_ok=True)
    final: dict[str, Any] = {}
    for part in ("train", "val"):
        sub = df[df["role"].eq(part)]
        if set(sub["label"]) - set(config.LABEL_SCHEMES[cfg.variant]):
            raise RuntimeError(f"{part}: ana şemada olmayan etiket var")
        sub[STD_COLS].reset_index(drop=True).to_parquet(processed_dir / f"{part}.parquet", index=False)
        final[part] = {"n": len(sub), "by_source": _counts(sub, cfg.variant),
                       "length_by_label": _length_stats(sub, cfg.variant)}
    for name in LOCKED_NAMES:
        sub = df[df["role"].eq(f"locked:{name}")]
        sub[STD_COLS].reset_index(drop=True).to_parquet(locked_dir / f"{name}.parquet", index=False)
        final[f"locked:{name}"] = {"n": len(sub), "by_source": _counts(sub, cfg.variant)}  # yalnızca sayılar
    quarantine[STD_COLS + ["role"]].reset_index(drop=True).to_parquet(interim_dir / "quarantine.parquet", index=False)
    pd.DataFrame(pair_rows, columns=["check", "similarity", "trainval_text", "locked_text", "locked_set"]).to_csv(
        interim_dir / "near_duplicate_pairs.csv", index=False, encoding="utf-8-sig")

    report.update(dropped=dropped, accounting=accounting, final=final)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
