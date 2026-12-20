"""v2'nin kilitli setlerde POST-HOC değerlendirmesi (ayrı dondurma kaydı; v1 kaydı ve sonuçları değişmez).

UYARI: v2, v1'in kilitli sonuçları (NotInject'teki aşırı savunma) görüldükten SONRA tasarlandı. Bu yüzden
bu sonuçlar bağımsız bir test değildir; iyimser kabul edilmeli ve raporda "post-hoc" diye etiketlenmelidir.
Bağımsız kanıt: hn_test (Dolly, 23_compare_v2.py).

Akış: v2 modellerinin val çalışma noktaları -> artifacts/freeze_v2.json (yeni freeze_id) -> her kilitli set
bu freeze_id ile BİR KEZ açılır -> results/locked_v2/ ; ardından v1 ile karşılaştırma tablosu.
Kullanım: python scripts/24_freeze_eval_v2.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from offai import config, guard  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.locked import LOCKED_SETS, predict_proba, run_locked_evaluation, sha256_path  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402
from offai.evaluation.operating import val_operating_points  # noqa: E402

M = config.ARTIFACTS / "models" / "v2"
FREEZE_V2 = config.ARTIFACTS / "freeze_v2.json"
V2 = {"lr_v2": {"kind": "tfidf_lr", "path": str(M / "lr_tfidf_v2.joblib"), "role": "v2_posthoc", "v1": "lr"},
      "deberta_small_v2_s42": {"kind": "transformer", "path": str(M / "deberta_small_v2_s42"), "role": "v2_posthoc",
                               "v1": "deberta_small_s42"}}


def main() -> int:
    if not FREEZE_V2.exists():
        val = load_split("val")
        y = val["label"].to_numpy(int)
        for mid, spec in V2.items():
            if not Path(spec["path"]).exists():
                sys.exit(f"DUR: {spec['path']} yok (önce 22_train_v2.py).")
            p, _ = predict_proba(spec, val["text"].tolist(), log=lambda *_: None)
            m = multiclass_metrics(y, np.asarray(p), config.labels())
            spec.update(val_macro_f1_recheck=m["macro_f1"], val_attack_recall=m["attack_recall"],
                        val_benign_false_alarm=m["benign_false_alarm_rate"],
                        operating=val_operating_points(y, np.asarray(p)), sha256=sha256_path(Path(spec["path"])))
            print(f"{mid}: val Macro-F1 {m['macro_f1']:.4f}")
        hashes = {"PROTOKOL.md": sha256_path(ROOT / "PROTOKOL.md"),
                  "data/processed/train_v2.parquet": sha256_path(config.DATA_PROCESSED / "train_v2.parquet")}
        for n in LOCKED_SETS:
            hashes[f"data/locked/{n}.parquet"] = sha256_path(config.DATA_LOCKED / f"{n}.parquet")
        rule = {"decision": "argmax", "variant": config.PRIMARY_VARIANT, "models": V2, "hashes": hashes,
                "predictions": [], "posthoc": True}
        rec = guard.freeze("v2_posthoc", rule, freeze_file=FREEZE_V2,
                           note="POST-HOC: v1 kilitli sonuçları görüldükten sonra tasarlandı; bağımsız test değildir.")
        print(f"freeze_v2.json yazıldı (freeze_id {rec['freeze_id'][:8]})")

    rep = run_locked_evaluation(root=ROOT, out_dir=config.RESULTS / "locked_v2", freeze_file=FREEZE_V2,
                                locked_dir=config.DATA_LOCKED, access_log=config.ACCESS_LOG, n_boot=1000)
    print(f"\nErişim: {rep['access']}  (POST-HOC)")
    for w in rep["warnings"]:
        print("UYARI:", w)

    v1 = json.loads((config.RESULTS / "locked" / "locked_metrics.json").read_text(encoding="utf-8"))["results"]
    rows = []
    for mid, spec in V2.items():
        for tag, res, key in (("v1", v1, spec["v1"]), ("v2 (post-hoc)", rep["results"], mid)):
            g = lambda s, k: res.get(s, {}).get(key, {}).get("attack", {}).get(k)  # noqa: E731
            pt = res.get("primary_test", {}).get(key, {})
            rows.append({"model": f"{'LR' if 'lr' in mid else 'DeBERTa'} {tag}",
                         "primary_macro_f1": pt.get("multiclass", {}).get("macro_f1"),
                         "primary_yanlış_alarm": g("primary_test", "benign_false_alarm_rate"),
                         "promptshield_yakalama": g("promptshield_test", "attack_recall"),
                         "promptshield_yanlış_alarm": g("promptshield_test", "benign_false_alarm_rate"),
                         "itw_yakalama": g("itw", "attack_recall"), "itw_yanlış_alarm": g("itw", "benign_false_alarm_rate"),
                         "deepset_yakalama": g("deepset", "attack_recall"),
                         "notinject_yanlış_alarm": g("notinject", "benign_false_alarm_rate")})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 230)
    print("\n=== v1 (dondurulmuş) ve v2 (post-hoc) — kilitli setler ===")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out = config.RESULTS / "v2"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "locked_v1_vs_v2.csv", index=False)
    print(f"\nKaydedildi: {out / 'locked_v1_vs_v2.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
