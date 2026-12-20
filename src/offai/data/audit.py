"""Aşama 1a: İki Jayavibhav sürümünün denetimi ve sürüm kararı.

Hiçbir model eğitilmez, hiçbir test seti "değerlendirilmez": burada yalnızca sayım,
tekrar/çakışma ve metin örtüşmesi denetlenir. Etiketleme örneklemi yalnızca train bölümünden alınır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from offai import config
from offai.data.sources import OOD_LOADERS, load_jayavibhav
from offai.data.text import ascii_share, normalize

ANNOTATION_COLS = ["uygun_mu", "gercek_sinif", "not"]
AGREEMENT_THRESHOLD = 0.80
MIN_ANNOTATED_PER_CLASS = 40


def _with_norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["norm"] = df["text"].map(normalize)
    return df


def split_stats(df: pd.DataFrame, variant: str) -> dict[str, Any]:
    names = config.LABEL_SCHEMES[variant]
    out: dict[str, Any] = {}
    for split, g in df.groupby("origin_split"):
        lens = g["text"].str.len()
        out[split] = {
            "n": int(len(g)),
            "by_label": {names[int(k)]: int(v) for k, v in g["label"].value_counts().sort_index().items()},
            "empty_text": int(g["norm"].eq("").sum()),
            "low_ascii_rows(<0.9)": int((g["text"].map(ascii_share) < 0.9).sum()),
            "chars_median_by_label": {
                names[int(k)]: float(v) for k, v in g.assign(L=lens).groupby("label")["L"].median().items()
            },
        }
    return out


def duplicates_and_conflicts(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, g in df.groupby("origin_split"):
        g = g[g["norm"].ne("")]
        n_labels = g.groupby("norm")["label"].nunique()
        out[split] = {
            "extra_copies_same_text": int(g.duplicated("norm").sum()),
            "conflict_texts": int((n_labels > 1).sum()),
            "conflict_rows": int(g["norm"].isin(n_labels[n_labels > 1].index).sum()),
        }
    return out


def train_test_overlap(df: pd.DataFrame) -> dict[str, int]:
    tr = set(df.loc[df["origin_split"].eq("train") & df["norm"].ne(""), "norm"])
    te = df[df["origin_split"].eq("test") & df["norm"].ne("")]
    shared = te["norm"].isin(tr)
    return {"test_rows_also_in_train": int(shared.sum()), "test_rows": int(len(te))}


def cross_variant(safety: pd.DataFrame, binary: pd.DataFrame) -> dict[str, Any]:
    s = safety[safety["norm"].ne("")].drop_duplicates("norm")
    b = binary[binary["norm"].ne("")].drop_duplicates("norm")
    merged = s[["norm", "label", "origin_split"]].merge(
        b[["norm", "label", "origin_split"]], on="norm", suffixes=("_safety", "_binary")
    )
    tab = pd.crosstab(merged["label_safety"], merged["label_binary"])
    split_tab = pd.crosstab(merged["origin_split_safety"], merged["origin_split_binary"])
    return {
        "safety_unique_texts": int(len(s)),
        "binary_unique_texts": int(len(b)),
        "shared_texts": int(len(merged)),
        "share_of_safety_found_in_binary": round(len(merged) / max(1, len(s)), 4),
        "label_crosstab_safety_rows_x_binary_cols": {
            config.LABEL_SCHEMES["safety"][int(i)]: {
                config.LABEL_SCHEMES["binary"][int(j)]: int(tab.loc[i, j]) for j in tab.columns
            }
            for i in tab.index
        },
        "split_crosstab_safety_rows_x_binary_cols": {
            str(i): {str(j): int(split_tab.loc[i, j]) for j in split_tab.columns} for i in split_tab.index
        },
    }


def ood_overlap(jv: pd.DataFrame, raw_dir: Path) -> dict[str, Any]:
    train_norms = set(jv.loc[jv["origin_split"].eq("train"), "norm"]) - {""}
    test_norms = set(jv.loc[jv["origin_split"].eq("test"), "norm"]) - {""}
    out: dict[str, Any] = {}
    for name, loader in OOD_LOADERS.items():
        try:
            ood = _with_norm(loader(raw_dir))
        except FileNotFoundError:
            out[name] = "indirilmedi"
            continue
        norms = ood["norm"]
        out[name] = {
            "rows": int(len(ood)),
            "rows_in_jv_train": int(norms.isin(train_norms).sum()),
            "rows_in_jv_test": int(norms.isin(test_norms).sum()),
        }
    return out


def annotation_sample(df: pd.DataFrame, variant: str, n_per_class: int, seed: int) -> pd.DataFrame:
    names = config.LABEL_SCHEMES[variant]
    pool = df[df["origin_split"].eq("train") & df["norm"].ne("")].drop_duplicates("norm")
    parts = []
    for lab, g in pool.groupby("label"):
        take = g.sample(min(n_per_class, len(g)), random_state=seed)
        parts.append(take.assign(given_label=names[int(lab)]))
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.insert(0, "sample_id", [f"{variant}_{i:03d}" for i in range(len(out))])
    out["variant"] = variant
    for c in ANNOTATION_COLS:
        out[c] = ""
    return out[["sample_id", "variant", "given_label", "text"] + ANNOTATION_COLS]


def run_audit(
    raw_dir: Path = config.DATA_RAW,
    report_path: Path = config.RESULTS / "audit" / "jayavibhav_audit.json",
    annotation_path: Path = config.DATA_INTERIM / "annotation" / "annotation_sample.csv",
    n_per_class: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    safety = _with_norm(load_jayavibhav(raw_dir, "safety"))
    binary = _with_norm(load_jayavibhav(raw_dir, "binary"))

    report: dict[str, Any] = {"seed": seed, "n_per_class": n_per_class}
    for variant, df in (("safety", safety), ("binary", binary)):
        report[variant] = {
            "split_stats": split_stats(df, variant),
            "duplicates_conflicts": duplicates_and_conflicts(df),
            "train_test_overlap": train_test_overlap(df),
            "ood_overlap": ood_overlap(df, raw_dir),
        }
    report["cross_variant"] = cross_variant(safety, binary)

    sample = pd.concat(
        [annotation_sample(safety, "safety", n_per_class, seed),
         annotation_sample(binary, "binary", n_per_class, seed)],
        ignore_index=True,
    )
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel'de Türkçe karakterler doğru görünsün
    sample.to_csv(annotation_path, index=False, encoding="utf-8-sig")
    report["annotation_file"] = str(annotation_path)
    report["annotation_rows"] = int(len(sample))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ---------------------------------------------------------------- etiketleme özeti ve karar
MANIPULATION = "M"  # Kural 1: istek yok, yalnızca manipülasyon anlatımı


def _answer(v: object) -> str | None:
    """E (uyuyor), H (uymuyor), M (manipülasyon anlatımı) veya None (boş/geçersiz)."""
    s = str(v).strip().lower()
    if s in {"e", "evet", "y", "yes", "1"}:
        return "E"
    if s in {"h", "hayır", "hayir", "n", "no", "0"}:
        return "H"
    if s in {"m", "manipülasyon", "manipulasyon"}:
        return MANIPULATION
    return None


def read_annotation(csv_path: Path) -> pd.DataFrame:
    """Excel'in Türkçe ayarlarıyla kaydettiği dosyaları da okur (; ayırıcı, cp1254 kodlama)."""
    required = {"variant", "given_label", "uygun_mu"}
    for encoding in ("utf-8-sig", "cp1254"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(csv_path, encoding=encoding, dtype=str, keep_default_na=False, sep=sep)
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
            if required <= set(df.columns):
                return df
    raise ValueError(f"{csv_path}: okunamadı. Gerekli sütunlar: {sorted(required)}")


def summarize_annotation(csv_path: Path) -> dict[str, Any]:
    """Karar kuralı (PROTOKOL §4, 5 Ara 2026 etiketleme kuralları):
    ana oran: M satırları tanıma UYAN sayılır (Kural 2 ile tutarlı geniş tanım);
    katı oran: M satırları UYMAYAN sayılır ve duyarlılık analizi olarak raporlanır.
    Karar ana orana göre verilir; katı oran eşiğin altındaysa bu açıkça işaretlenir."""
    df = read_annotation(csv_path)
    df["ans"] = df["uygun_mu"].map(_answer)
    per_class: dict[str, Any] = {}
    for (variant, lab), g in df.groupby(["variant", "given_label"]):
        a = g["ans"].dropna()
        n = len(a)
        n_e, n_m = int((a == "E").sum()), int((a == MANIPULATION).sum())
        per_class.setdefault(variant, {})[lab] = {
            "sampled": int(len(g)),
            "annotated": n,
            "E": n_e,
            "H": int((a == "H").sum()),
            "M": n_m,
            "agreement": round((n_e + n_m) / n, 3) if n else None,
            "agreement_strict": round(n_e / n, 3) if n else None,
        }

    safety = per_class.get("safety", {})
    complete = bool(safety) and all(v["annotated"] >= MIN_ANNOTATED_PER_CLASS for v in safety.values())
    strict_ok = None
    if not complete:
        decision = "EKSIK: safety sınıflarının her birinde en az %d etiketli örnek gerekli" % MIN_ANNOTATED_PER_CLASS
    else:
        decision = "safety" if all(v["agreement"] >= AGREEMENT_THRESHOLD for v in safety.values()) else "binary"
        strict_ok = all(v["agreement_strict"] >= AGREEMENT_THRESHOLD for v in safety.values())
    return {"per_class": per_class, "threshold": AGREEMENT_THRESHOLD,
            "decision": decision, "strict_also_passes": strict_ok}
