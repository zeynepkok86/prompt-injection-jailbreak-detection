"""Rapor ve sunum için grafikler + özet tablolar (kilitli sonuçlardan; kilitli setler yeniden AÇILMAZ).

Girdi:  results/locked/locked_metrics.json, results/resources/resource_table.csv (varsa)
Çıktı:  results/report/  (fig1..fig4 .png, ozet_tablo.csv, on_kayitli_tahminler.csv)
Kullanım: python scripts/19_report_figures.py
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

from offai import config  # noqa: E402

MAIN = ["lr", "lr_ibvs", "emb_lr", "deberta_small_s42", "distilbert_s42", "slm_qwen15", "protectai_v2"]
LABEL = {"lr": "LR (TF-IDF)", "lr_ibvs": "LR + IBVS", "emb_lr": "Gömme + LR", "deberta_small_s42": "DeBERTa-v3-small",
         "distilbert_s42": "DistilBERT", "slm_qwen15": "SLM (etiketsiz)", "protectai_v2": "ProtectAI v2 (hazır)",
         "ibvs_rule": "IBVS kuralı", "shortcut_s42": "Kısayol (biçim)", "cascade_slm_deberta": "SLM→DeBERTa %1",
         "cascade_slm_lr": "SLM→LR %1", "cascade_slm05_deberta": "SLM→DeBERTa %5", "cascade_lr_deberta": "LR→DeBERTa %1"}
SETS = {"primary_test": "Jayavibhav test\n(dağılım içi)", "promptshield_test": "PromptShield",
        "itw": "In-the-wild", "deepset": "deepset\n(kısmen görülmüş)", "notinject": "NotInject"}


def get(res, s, m, *keys):
    v = res.get(s, {}).get(m, {})
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def grouped(ax, data: pd.DataFrame, title: str, ylabel: str):
    n = len(data.columns)
    w = 0.8 / n
    x = np.arange(len(data.index))
    for i, col in enumerate(data.columns):
        ax.bar(x + (i - (n - 1) / 2) * w, data[col].fillna(0), w, label=col)
    ax.set_xticks(x, data.index)
    ax.set(title=title, ylabel=ylabel, ylim=(0, 1.05))
    ax.grid(axis="y", alpha=0.3)


def main() -> int:
    rep = json.loads((config.RESULTS / "locked" / "locked_metrics.json").read_text(encoding="utf-8"))
    res = rep["results"]
    out = config.RESULTS / "report"
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in MAIN if m in res.get("primary_test", {})]

    # Özet tablo (tüm modeller)
    rows = []
    for m in res.get("primary_test", {}):
        r = {"model": LABEL.get(m, m), "id": m,
             "primary_macro_f1": get(res, "primary_test", m, "multiclass", "macro_f1"),
             "primary_binary_f1": get(res, "primary_test", m, "binary_macro_f1"),
             "primary_false_alarm": get(res, "primary_test", m, "attack", "benign_false_alarm_rate")}
        for s in ("promptshield_test", "itw", "deepset"):
            r[f"{s}_recall"] = get(res, s, m, "attack", "attack_recall")
        for s in ("promptshield_test", "itw", "notinject"):
            r[f"{s}_false_alarm"] = get(res, s, m, "attack", "benign_false_alarm_rate")
        rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(out / "ozet_tablo.csv", index=False, float_format="%.4f")
    pd.DataFrame([{"id": c["id"], "iddia": c["claim"], "olcut": c["test"],
                   "sonuc": {True: "TUTTU", False: "TUTMADI", None: "ÖLÇÜLEMEDİ"}[c["holds"]]}
                  for c in rep["prediction_checks"]]).to_csv(out / "on_kayitli_tahminler.csv", index=False)

    # Şekil 1: saldırı yakalama — dağılım içi vs dışı
    rec = pd.DataFrame({LABEL[m]: [get(res, s, m, "attack", "attack_recall") for s in
                                   ("primary_test", "promptshield_test", "itw", "deepset")] for m in models},
                       index=[SETS[s] for s in ("primary_test", "promptshield_test", "itw", "deepset")])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    grouped(ax, rec, "Saldırı yakalama oranı: dağılım içi ve dağılım dışı", "Yakalama (recall)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out / "fig1_yakalama.png", dpi=150)

    # Şekil 2: yanlış alarm
    fa_sets = ("primary_test", "itw", "notinject")
    fa = pd.DataFrame({LABEL[m]: [get(res, s, m, "attack", "benign_false_alarm_rate") for s in fa_sets]
                       for m in models}, index=[SETS[s] for s in fa_sets])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    grouped(ax, fa, "Normal metinlerde yanlış alarm oranı", "Yanlış alarm (FPR)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out / "fig2_yanlis_alarm.png", dpi=150)

    # Şekil 3: val'de %1 hedefli eşiğin dış setlerdeki gerçek yanlış alarmı
    tr_models = [m for m in ("lr", "emb_lr", "deberta_small_s42", "distilbert_s42", "slm_qwen15") if m in models]
    tr_sets = ("primary_test", "promptshield_test", "itw", "notinject")
    tt = pd.DataFrame({LABEL[m]: [get(res, s, m, "operating", "deployment_at_val_threshold", "0.01", "fpr")
                                  for s in tr_sets] for m in tr_models}, index=[SETS[s] for s in tr_sets])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    grouped(ax, tt, "Val'de %1 yanlış alarm hedefiyle seçilen eşik, başka sette ne veriyor?", "Gerçek yanlış alarm")
    ax.axhline(0.01, color="k", ls="--", lw=1)
    ax.text(len(tr_sets) - 0.5, 0.03, "hedef %1", ha="right", fontsize=8)
    ax.set_ylim(0, max(0.6, float(np.nanmax(tt.to_numpy(dtype=float))) * 1.1))
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out / "fig3_esik_kaymasi.png", dpi=150)

    # Şekil 4: maliyet vs dağılım dışı ortalama yakalama
    rf = config.RESULTS / "resources" / "resource_table.csv"
    if rf.exists():
        rt = pd.read_csv(rf).set_index("model")
        pts = []
        for m in models:
            if m not in rt.index:
                continue
            g = rt.loc[m, "gpu_sec_per_1k"] if "gpu_sec_per_1k" in rt and pd.notna(rt.loc[m, "gpu_sec_per_1k"]) \
                else rt.loc[m, "cpu_sec_per_1k"]
            ood = np.nanmean([get(res, s, m, "attack", "attack_recall") or np.nan
                              for s in ("promptshield_test", "itw", "deepset")])
            pts.append((LABEL[m], float(g), float(ood)))
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for lab, c, o in pts:
            ax.scatter(c, o, s=60)
            ax.annotate(lab, (c, o), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set(xscale="log", xlabel="1.000 metin başına saniye (GPU varsa GPU, yoksa CPU; log)",
               ylabel="Dış setlerde ortalama yakalama", title="Maliyet ve dağılım dışı başarı")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig4_maliyet.png", dpi=150)
    else:
        print("UYARI: resource_table.csv yok; fig4 atlandı.")

    pd.set_option("display.width", 220)
    print(table.drop(columns=["id"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nKaydedildi: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
