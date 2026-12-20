"""Nihai sistemin ve bütün sürümlerin ortak (ikili) ölçütlerle değerlendirilmesi — POST-HOC.

Neden: v1/v2 3 sınıflı, v3/v4 4 sınıflı. Kilitli setlerde jailbreak sınıfının gerçek örneği olmadığı için
4 sınıflı Macro-F1, jailbreak sınıfının F1'ini 0 sayarak ortalamayı düşürür (ör. 4 sınıflı Macro-F1 ≈ 0,75).
Bu yüzden sürümler arası karşılaştırma İKİLİ ölçütlerle (saldırı = benign dışı her sınıf) yapılır:
precision, recall, F1, yanlış alarm oranı (FPR) ve 2x2 karışıklık matrisi.

Demo karar mekanizması iki sistem olarak ayrıca ölçülür:
  - "Sistem (yalnız v2 kararı)"        : DeBERTa v2 saldırı derse saldırı.
  - "Sistem (v2 kararı + v4 uyarısı)"  : DeBERTa v2 VEYA DeBERTa v4 saldırı derse saldırı (uyarı da alarm sayılır).

KİLİTLİ SETLER YENİDEN AÇILMAZ: yalnızca results/locked*/<set>/ altında daha önce kaydedilmiş olasılıklar
(proba_*.npy) ve etiket meta verisi (meta.parquet, metin içermez) okunur; guard çağrılmaz, erişim kaydı değişmez.

  python scripts/31_eval_final_system.py              # kilitli setler (kayıtlı tahminlerden)
  python scripts/31_eval_final_system.py --unlocked   # + val, hn_test, jb_test, tc_test (modeller çalıştırılır)
Çıktı: results/final/binary_metrics.csv, results/final/confusion_matrices.json, results/final/primary_macro_f1.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from offai import config  # noqa: E402

LOCKED = ["primary_test", "promptshield_test", "itw", "deepset", "notinject"]
# (görünen ad, sonuç klasörü, model kimliği)
VERSIONS = [
    ("LR v1", "locked", "lr"), ("DeBERTa v1", "locked", "deberta_small_s42"),
    ("LR v2", "locked_v2", "lr_v2"), ("DeBERTa v2", "locked_v2", "deberta_small_v2_s42"),
    ("LR v3", "locked_v3", "lr_v3"), ("DeBERTa v3", "locked_v3", "deberta_small_v3_s42"),
    ("LR v4", "locked_v4", "lr_v4"), ("DeBERTa v4", "locked_v4", "deberta_small_v4_s42"),
]
SYS_V2 = "Sistem (yalnız v2 kararı)"
SYS_V2V4 = "Sistem (v2 kararı + v4 uyarısı)"


def binary(y_att: np.ndarray, p_att: np.ndarray) -> dict:
    tp = int((p_att & y_att).sum()); fp = int((p_att & ~y_att).sum())
    fn = int((~p_att & y_att).sum()); tn = int((~p_att & ~y_att).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp + fn) and (tp + fp) and (prec + rec) else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"n": len(y_att), "saldiri": int(y_att.sum()), "normal": int((~y_att).sum()),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "f1": f1, "yanlis_alarm": fpr}


def load_locked(folder: str, mid: str, name: str) -> tuple[np.ndarray, pd.DataFrame] | None:
    d = config.RESULTS / folder / name
    f = d / f"proba_{mid}.npy"
    if not f.exists() or not (d / "meta.parquet").exists():
        return None
    return np.load(f), pd.read_parquet(d / "meta.parquet")


def truth(meta: pd.DataFrame) -> np.ndarray:
    if "is_attack" in meta:
        return meta["is_attack"].to_numpy().astype(bool)
    return meta["label"].to_numpy(int) != 0


def locked_part() -> tuple[list[dict], dict, list[dict]]:
    rows, cms, macro = [], {}, []
    for name in LOCKED:
        probs, metas = {}, {}
        for disp, folder, mid in VERSIONS:
            got = load_locked(folder, mid, name)
            if got is None:
                print(f"[atla] {disp} / {name}: kayıtlı tahmin yok")
                continue
            probs[disp], metas[disp] = got
        if not probs:
            continue
        ref = next(iter(metas.values()))
        for disp, m in metas.items():   # bütün sürümler aynı satır sırasında mı?
            if len(m) != len(ref) or not np.array_equal(truth(m), truth(ref)):
                raise RuntimeError(f"{name}: {disp} meta verisi diğer sürümlerle hizalı değil")
        y = truth(ref)
        preds = {d: p.argmax(1) != 0 for d, p in probs.items()}
        if "DeBERTa v2" in preds:
            preds[SYS_V2] = preds["DeBERTa v2"]
            if "DeBERTa v4" in preds:
                preds[SYS_V2V4] = preds["DeBERTa v2"] | preds["DeBERTa v4"]
        for disp, pa in preds.items():
            r = {"set": name, "model": disp, **binary(y, pa)}
            rows.append(r)
            cms[f"{name} | {disp}"] = {"gercek_saldiri": {"tahmin_saldiri": r["TP"], "tahmin_normal": r["FN"]},
                                      "gercek_normal": {"tahmin_saldiri": r["FP"], "tahmin_normal": r["TN"]}}
        if name == "primary_test" and "label" in ref:
            yl = ref["label"].to_numpy(int)
            present = sorted(np.unique(yl).tolist())
            for disp, p in probs.items():
                pl = p.argmax(1)
                macro.append({"model": disp, "sinif_sayisi": p.shape[1],
                              "macro_f1_mevcut_siniflar": f1_score(yl, pl, labels=present, average="macro", zero_division=0),
                              "macro_f1_tum_siniflar": f1_score(yl, pl, labels=list(range(p.shape[1])), average="macro", zero_division=0),
                              "jailbreak_tahmin_sayisi": int((pl == 3).sum()) if p.shape[1] == 4 else 0})
    return rows, cms, macro


def unlocked_part() -> list[dict]:
    from offai.data.io import load_split
    from offai.evaluation.locked import load_predictor
    M = config.ARTIFACTS / "models"
    specs = {"DeBERTa v2": {"kind": "transformer", "path": str(M / "v2" / "deberta_small_v2_s42")},
             "DeBERTa v4": {"kind": "transformer", "path": str(M / "v4" / "deberta_small_v4_s42")}}
    sets = {s: load_split(s) for s in ("val", "hn_test", "jb_test", "tc_test")}
    preds = {}
    for disp, spec in specs.items():
        if not Path(spec["path"]).exists():
            print(f"[atla] {disp}: model klasörü yok"); continue
        fn, _ = load_predictor(spec, log=lambda *_: None)
        for s, df in sets.items():
            preds[(disp, s)] = np.asarray(fn(df["text"].astype(str).tolist())).argmax(1) != 0
        del fn
    rows = []
    for s, df in sets.items():
        y = df["label"].to_numpy(int) != 0
        cand = {d: preds[(d, s)] for d in specs if (d, s) in preds}
        if "DeBERTa v2" in cand:
            cand[SYS_V2] = cand["DeBERTa v2"]
            if "DeBERTa v4" in cand:
                cand[SYS_V2V4] = cand["DeBERTa v2"] | cand["DeBERTa v4"]
        for d, pa in cand.items():
            rows.append({"set": s, "model": d, **binary(y, pa)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unlocked", action="store_true", help="val, hn_test, jb_test, tc_test için modelleri de çalıştır")
    a = ap.parse_args()
    out = config.RESULTS / "final"
    out.mkdir(parents=True, exist_ok=True)
    rows, cms, macro = locked_part()
    if a.unlocked:
        rows += unlocked_part()
    df = pd.DataFrame(rows)
    df.to_csv(out / "binary_metrics.csv", index=False, encoding="utf-8")
    (out / "confusion_matrices.json").write_text(json.dumps(cms, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 250)
    fmt = lambda v: "-" if pd.isna(v) else f"{v:.3f}"
    print("=== İkili ölçütler (saldırı = benign dışı her sınıf) — kilitli setler kayıtlı tahminlerden, POST-HOC ===")
    for s, g in df.groupby("set", sort=False):
        print(f"\n[{s}]  n={int(g['n'].iloc[0])}  saldırı={int(g['saldiri'].iloc[0])}  normal={int(g['normal'].iloc[0])}")
        print(g[["model", "precision", "recall", "f1", "yanlis_alarm", "TP", "FP", "FN", "TN"]]
              .to_string(index=False, formatters={c: fmt for c in ("precision", "recall", "f1", "yanlis_alarm")}))
    if macro:
        mdf = pd.DataFrame(macro)
        mdf.to_csv(out / "primary_macro_f1.csv", index=False, encoding="utf-8")
        print("\n=== primary_test Macro-F1: mevcut sınıflar (0-2) ile tüm sınıflar karşılaştırması ===")
        print(mdf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("Not: 4 sınıflı modellerde 'tüm sınıflar' ortalaması, testte hiç bulunmayan jailbreak sınıfının F1'ini 0 sayar;"
              " sürümler arası karşılaştırmada 'mevcut sınıflar' veya ikili F1 kullanılmalıdır.")
    print(f"\nKaydedildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
