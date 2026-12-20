"""Aşama 1b (devam): Doldurulmuş etiketleme dosyasını özetler ve sürüm kararını önerir.

Kullanım:  python scripts/02b_annotation_summary.py [csv_yolu]
Çıktı:     results/audit/annotation_summary.json

Karar kuralı (PROTOKOL.md §4): safety sürümünün her sınıfında en az 40 etiketli örnek varsa
ve her sınıfta tanıma uyan örnek oranı >= %80 ise "safety", değilse "binary".
M (manipülasyon anlatımı) satırları ana oranda uyan, katı oranda uymayan sayılır.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offai import config  # noqa: E402
from offai.data.audit import summarize_annotation  # noqa: E402


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATA_INTERIM / "annotation" / "annotation_sample.csv"
    s = summarize_annotation(csv_path)
    for variant, classes in s["per_class"].items():
        print(f"\n[{variant}]")
        for lab, v in classes.items():
            fmt = lambda x: "-" if x is None else f"%{100 * x:.0f}"
            print(f"   {lab:<16} etiketlenen {v['annotated']:>3}/{v['sampled']:<3} "
                  f"E={v['E']:<3} M={v['M']:<3} H={v['H']:<3} "
                  f"oran {fmt(v['agreement'])}  (katı: {fmt(v['agreement_strict'])})")
    print(f"\nEşik: %{100 * s['threshold']:.0f}")
    print("KARAR ÖNERİSİ:", s["decision"])
    if s["strict_also_passes"] is False:
        print("DİKKAT: M satırları uymayan sayılınca (katı oran) eşik geçilmiyor. Raporda belirtilecek.")
    elif s["strict_also_passes"]:
        print("Katı oranla da eşik geçiliyor: karar M satırlarının nasıl sayıldığına bağlı değil.")
    if s["decision"] in config.LABEL_SCHEMES and s["decision"] != config.PRIMARY_VARIANT:
        print(f"-> src/offai/config.py içinde PRIMARY_VARIANT = \"{s['decision']}\" yapın ve PROTOKOL.md'ye işleyin.")

    out = config.RESULTS / "audit" / "annotation_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Kaydedildi:", out)
    return 0 if s["decision"] in config.LABEL_SCHEMES else 1


if __name__ == "__main__":
    raise SystemExit(main())
