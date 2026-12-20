"""Jayavibhav safety: train'de de geçen test satırlarının sınıf dağılımı."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offai.data.sources import load_jayavibhav  # noqa: E402
from offai.data.text import normalize  # noqa: E402

d = load_jayavibhav(ROOT / "data" / "raw", "safety")
d["n"] = d["text"].map(normalize)
train_norms = set(d.loc[d["origin_split"] == "train", "n"])
test = d[d["origin_split"] == "test"]
leak = test[test["n"].isin(train_norms)]

print("Train'de de geçen test satırları:", len(leak), "/", len(test))
print("\nSınıfa göre (sızan / o sınıfın test satırı):")
for cls, n in leak["attack_type"].value_counts().items():
    total = int((test["attack_type"] == cls).sum())
    print(f"   {cls:<16}{n:>5} / {total:<6} (%{100 * n / total:.1f})")