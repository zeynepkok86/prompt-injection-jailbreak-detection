"""Aşama 1b: İki Jayavibhav sürümünü denetler ve etiketleme örneklemini üretir.

Kullanım:  python scripts/02_audit_jayavibhav.py
Çıktılar:  results/audit/jayavibhav_audit.json
           data/interim/annotation/annotation_sample.csv   (ham metin içerir, paylaşmayın)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offai.data.audit import run_audit  # noqa: E402


def main() -> None:
    r = run_audit()
    for variant in ("safety", "binary"):
        v = r[variant]
        print(f"\n================ jayavibhav {variant} ================")
        for split, s in v["split_stats"].items():
            print(f"[{split}] n={s['n']}  sınıflar={s['by_label']}")
            print(f"        boş={s['empty_text']}  ASCII-dışı satır={s['low_ascii_rows(<0.9)']}"
                  f"  medyan uzunluk={s['chars_median_by_label']}")
        for split, d in v["duplicates_conflicts"].items():
            print(f"[{split}] fazladan tekrar={d['extra_copies_same_text']}  "
                  f"etiket çakışması={d['conflict_texts']} metin / {d['conflict_rows']} satır")
        o = v["train_test_overlap"]
        print(f"train-test örtüşmesi: {o['test_rows_also_in_train']} / {o['test_rows']} test satırı")
        print("dış setlerle örtüşme:")
        for name, info in v["ood_overlap"].items():
            print(f"   {name:<18}{info}")

    c = r["cross_variant"]
    print("\n================ iki sürüm arasında ================")
    print(f"ortak metin: {c['shared_texts']}  (safety metinlerinin %{100 * c['share_of_safety_found_in_binary']:.1f}'i binary'de var)")
    print("etiket eşleşmesi (satır: safety, sütun: binary):")
    for k, v in c["label_crosstab_safety_rows_x_binary_cols"].items():
        print(f"   {k:<16}{v}")
    print("bölme eşleşmesi (satır: safety, sütun: binary):", c["split_crosstab_safety_rows_x_binary_cols"])

    print(f"\nEtiketleme dosyası: {r['annotation_file']}  ({r['annotation_rows']} satır)")
    print("Sonraki adım: docs/ETIKETLEME_REHBERI.md'ye göre 'uygun_mu' sütununu doldurun,")
    print("sonra: python scripts/02b_annotation_summary.py")


if __name__ == "__main__":
    main()
