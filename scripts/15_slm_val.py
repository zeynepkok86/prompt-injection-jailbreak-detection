"""R2: Etiketsiz SLM skoru ve kademeli sistem (yalnızca val; kilitli setlere dokunmaz).

1. Qwen2.5-1.5B-Instruct ile her val metnine sıfır-atış saldırı skoru verir (eğitim YOK).
2. SLM'nin tek başına ikili başarısını raporlar (ROC-AUC, TPR@%1/%5/%10).
3. Bant eşiklerini val'de sabit kuralla seçer (emin bölgelerde hata <= %1).
4. Kademeyi iki yedek modelle değerlendirir: DeBERTa (seed 42) ve LR (seed 42).
5. results/slm/ altına skorları ve slm_val.json'u yazar; 12_freeze.py bunları dondurmaya ekler.

İlk çalıştırmada model iner (~3,1 GB): bunun için HF_HUB_OFFLINE'ı AÇMAYIN. Sonraki çalıştırmalarda açın.
Kullanım:  python scripts/15_slm_val.py [--batch 8] [--limit 0]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.cascade import cascade_summary, choose_band  # noqa: E402
from offai.evaluation.operating import FPR_LEVELS, tpr_at_fpr_roc  # noqa: E402
from offai.models.slm import SLMConfig, SLMScorer  # noqa: E402

FALLBACKS = {"deberta_small_s42": config.RESULTS / "transformer" / "preds" / "deberta_small_s42.npy",
             "lr": config.RESULTS / "classical" / "preds" / "lr_s42.npy"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="deneme için ilk N val metni (0 = hepsi)")
    args = ap.parse_args()

    val = load_split("val")
    if args.limit:
        val = val.iloc[: args.limit]
    texts = val["text"].astype(str).tolist()
    y = val["label"].to_numpy(int)
    y_bin = (y != 0).astype(int)
    fp = hashlib.sha256("\n".join(texts).encode()).hexdigest()

    out = config.RESULTS / "slm"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "val_scores.npy"
    meta_f = out / "val_scores.json"
    cfg = SLMConfig(batch=args.batch)
    if cache.exists() and meta_f.exists() and json.loads(meta_f.read_text(encoding="utf-8"))["fingerprint"] == fp:
        s = np.load(cache)
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        print(f"[önbellek] {len(s)} val skoru")
    else:
        scorer = SLMScorer(cfg)
        print(f"SLM: {cfg.model_name} | {scorer.n_params / 1e9:.2f}B parametre | {scorer.device} | "
              f"Yes id {scorer.yes_ids} No id {scorer.no_ids}")
        t0 = time.perf_counter()
        s = scorer.score(texts, log=print)
        secs = time.perf_counter() - t0
        np.save(cache, s)
        meta = {"fingerprint": fp, "n": len(s), "seconds": secs, "truncated_share": scorer.last_truncated_share,
                **scorer.info()}
        meta_f.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Süre: {secs:.0f} sn ({secs / len(s) * 1000:.1f} sn / 1.000 metin) | "
              f"kesilen metin: {scorer.last_truncated_share:.1%}")

    if not np.isfinite(s).all():
        sys.exit("DUR: SLM skorlarında NaN/sonsuz var.")
    print("\n=== SLM tek başına (etiketsiz, val) ===")
    print(f"ROC-AUC {roc_auc_score(y_bin, s):.4f} | " + " | ".join(
        f"TPR@%{f * 100:g} {tpr_at_fpr_roc(y_bin, s, f):.3f}" for f in FPR_LEVELS))
    for c, name in config.labels().items():
        m = y == c
        print(f"   {name:<16} n={m.sum():>5}  ortalama skor {s[m].mean():.3f}  "
              f"skor>=0.5 payı {(s[m] >= 0.5).mean():.1%}")

    band = choose_band(y_bin, s)
    print(f"\nBant (kural: emin bölgelerde hata <= %{band['max_err'] * 100:g}, bölge >= {band['min_zone']} örnek): "
          f"t_low {band['t_low']:.4f}  t_high {band['t_high']:.4f}")

    res = {"slm": meta | {"cache": str(cache)}, "band": band, "cascades": {}}
    print(f"\n{'yedek model':<20} {'SLM karar':>9} {'yedeğe':>7} {'hata(benign)':>12} {'hata(saldırı)':>13} "
          f"{'kademe F1':>9} {'yedek F1':>8} {'yanlış alarm':>12}")
    for fb, path in FALLBACKS.items():
        if not path.exists():
            print(f"   [atla] {fb}: {path} yok")
            continue
        pf = np.load(path)[: len(y)]
        r = cascade_summary(y_bin, s, pf, band)
        res["cascades"][f"cascade_slm_{fb.split('_')[0]}"] = {"fallback": fb, "val": r}
        eb = "—" if r["error_in_slm_benign_zone"] is None else f"{r['error_in_slm_benign_zone']:.2%}"
        ea = "—" if r["error_in_slm_attack_zone"] is None else f"{r['error_in_slm_attack_zone']:.2%}"
        print(f"{fb:<20} {r['slm_decided_share']:>9.1%} {r['fallback_share']:>7.1%} {eb:>12} {ea:>13} "
              f"{r['binary_macro_f1']:>9.4f} {r['fallback_alone_binary_macro_f1']:>8.4f} "
              f"{r['benign_false_alarm_rate']:>12.2%}")
    if args.limit:
        print("\nNOT: --limit ile çalıştı; slm_val.json YAZILMADI (dondurmaya yalnızca tam val girer).")
        return 0
    (out / "slm_val.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nKaydedildi: {out / 'slm_val.json'} (12_freeze.py bunu dondurmaya ekler)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
