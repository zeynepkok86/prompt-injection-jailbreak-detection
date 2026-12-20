"""Aşama 1c: Ana veri + dış testleri birleştirip train / val / kilitli setleri üretir.

Kullanım:  python scripts/03_build_dataset.py
Ön koşul:  results/audit/annotation_summary.json içindeki karar, config.PRIMARY_VARIANT ile aynı olmalı.
           (Yalnızca bilerek atlamak için: --skip-decision-check)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offai import config  # noqa: E402
from offai.data.build import BuildConfig, build  # noqa: E402


def check_decision() -> None:
    path = config.RESULTS / "audit" / "annotation_summary.json"
    if not path.exists():
        sys.exit("DUR: Sürüm kararı yok. Önce 02_audit_jayavibhav.py ve 02b_annotation_summary.py çalıştırın.")
    decision = json.loads(path.read_text(encoding="utf-8"))["decision"]
    if decision != config.PRIMARY_VARIANT:
        sys.exit(f"DUR: Etiketleme kararı '{decision}', config.PRIMARY_VARIANT '{config.PRIMARY_VARIANT}'. "
                 "İkisini eşitleyin ve PROTOKOL.md'ye işleyin.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-decision-check", action="store_true")
    args = ap.parse_args()
    if not args.skip_decision_check:
        check_decision()

    r = build(cfg=BuildConfig(variant=config.PRIMARY_VARIANT))
    print(f"Ana sürüm: {config.PRIMARY_VARIANT}\n")
    print("=== Atılan satırlar ===")
    for reason, n in r["dropped"].items():
        print(f"  {reason:<30}{n:>8}")
    a = r["accounting"]
    print(f"\nMuhasebe: yüklenen {a['loaded']} = kalan {a['final']} + atılan {a['dropped_total']}"
          f"  -> {'TAMAM' if a['balanced'] else 'HATA'}")
    print("Kilitli setlerle ortak olduğu için train/val'den çıkarılan:", r["leak_rows_removed_by_locked_set"])

    print("\n=== Son tablo ===")
    for part, info in r["final"].items():
        print(f"[{part}] toplam {info['n']}")
        for src, counts in info["by_source"].items():
            print(f"     {src:<14}{counts}")
    print("\n=== Train uzunluk (karakter) ===")
    for lab, s in r["final"]["train"]["length_by_label"].items():
        print(f"   {lab:<16} n={s['n']:<7} medyan={s['chars_median']:.0f}  p95={s['chars_p95']:.0f}")


if __name__ == "__main__":
    main()
