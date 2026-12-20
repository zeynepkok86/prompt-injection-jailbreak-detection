"""Aşama 4b: Kilitli setlerde TEK SEFERLİK değerlendirme.

Önce: python scripts/12_freeze.py --confirm  (dondurma)
Sonra: python scripts/13_evaluate_locked.py

- Dondurmadaki model/veri özetlerini kontrol eder; değişen dosya varsa durur.
- Her kilitli seti guard.open_locked ile bir kez açar; tüm dondurulmuş modeller aynı anda tahmin eder.
- Olasılıklar ve etiketler (metin YOK) results/locked/<set>/ altına yazılır. Betik yeniden çalıştırılırsa
  setler tekrar açılmaz, kayıtlı tahminlerden metrik yeniden hesaplanır.
- Tahminler bitmeden betik çökerse, o set için tek seferlik "kurtarma" erişimi yapılır ve günlüğe işlenir.
- Çıktılar: results/locked/locked_metrics.json, locked_summary.csv, ön kayıtlı tahmin kontrolleri.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import pandas as pd  # noqa: E402

from offai import config  # noqa: E402
from offai.evaluation.locked import run_locked_evaluation  # noqa: E402


def fmt(v):
    return "—" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    if not config.FREEZE_FILE.exists():
        sys.exit("DUR: Dondurma yok. Önce: python scripts/12_freeze.py --confirm")

    rep = run_locked_evaluation(root=ROOT, out_dir=config.RESULTS / "locked", freeze_file=config.FREEZE_FILE,
                                locked_dir=config.DATA_LOCKED, access_log=config.ACCESS_LOG, n_boot=args.n_boot)

    print(f"\nDondurma {rep['freeze_id'][:8]} ({rep['model_id']}) | erişim: {rep['access']}")
    for w in rep["warnings"]:
        print("UYARI:", w)

    t = rep["table"].set_index("model")
    print("\n=== Özet (saldırı = injection veya harmful tahmini) ===")
    print(t.map(fmt).to_string())

    pt = rep["results"].get("primary_test", {})
    if pt:
        print("\n=== primary_test (dağılım içi) Macro-F1, %95 GA ===")
        for m, r in pt.items():
            if r.get("binary_only"):
                print(f"  {m:<20} (ikili model) ikili Macro-F1 {fmt(r['binary_macro_f1'])}")
                continue
            ci = r.get("macro_f1_ci95") or [None, None]
            print(f"  {m:<20} {fmt(r['multiclass']['macro_f1'])} [{fmt(ci[0])}, {fmt(ci[1])}]")

    print("\n=== Dış setlerde saldırı yakalama, %95 GA ===")
    for s in ("promptshield_test", "itw", "deepset"):
        for m, r in rep["results"].get(s, {}).items():
            a = r["attack"]
            ci = a.get("attack_recall_ci95") or [None, None]
            extra = f"  kesilen: {r['truncated_share']:.1%}" if "truncated_share" in r else ""
            print(f"  {s:<18} {m:<20} {fmt(a['attack_recall'])} [{fmt(ci[0])}, {fmt(ci[1])}]{extra}")
    print(f"\nNOT: {rep['notes']['deepset']}")

    itw = rep["results"].get("itw", {})
    if itw:
        print("\n=== itw jailbreak satırları hangi sınıfa düşüyor? ===")
        for m, r in itw.items():
            sh = r["attack"]["by_attack_type"].get("jailbreak", {}).get("predicted_share", {})
            print(f"  {m:<20} " + "  ".join(f"{k} {v:.1%}" for k, v in sh.items()))

    print("\n=== Val'de seçilen eşikle gerçek yanlış alarm ve yakalama (hedef FPR %1 / %5 / %10) ===")
    for sname, per in rep["results"].items():
        for m, r in per.items():
            op = r.get("operating")
            if not op:
                continue
            d = op["deployment_at_val_threshold"]
            cells = "  ".join(f"FPR {fmt(d[k]['fpr'])} TPR {fmt(d[k]['tpr'])}" for k in ("0.01", "0.05", "0.1"))
            print(f"  {sname:<18} {m:<20} {cells}")

    casc = [(sname, m, r["cascade"]) for sname, per in rep["results"].items() for m, r in per.items() if "cascade" in r]
    if casc:
        print("\n=== Kademe (SLM -> etiketli model) ===")
        for sname, m, c in casc:
            print(f"  {sname:<18} {m:<22} SLM karar {c['slm_decided_share']:.1%} | yedeğe {c['fallback_share']:.1%} | "
                  f"ikili F1 {fmt(c['binary_macro_f1'])} (yedek tek başına {fmt(c['fallback_alone_binary_macro_f1'])})")

    print("\n=== Ön kayıtlı tahminler ===")
    for c in rep["prediction_checks"]:
        verdict = {True: "TUTTU", False: "TUTMADI", None: "ÖLÇÜLEMEDİ"}[c["holds"]]
        print(f"  {c['id']} {verdict:<10} {c['claim']}")
        print(f"      ölçüt: {c['test']}")
        print(f"      gözlem: {c['observed']}")
    print(f"\nKaydedildi: {config.RESULTS / 'locked'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
