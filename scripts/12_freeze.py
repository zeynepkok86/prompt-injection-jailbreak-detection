"""Aşama 4a: Dondurma. Finalistleri ve referans modelleri sabitler; geri alınamaz.

1. results/finalists.json'dan finalistleri okur.
2. Klasik modelleri (LR, kısayol, gömme+LR) train'de yeniden eğitip artifacts/models/ altına kaydeder.
3. HER modeli val'de yeniden değerlendirip Aşama 2/3'te kaydedilen sonuçla karşılaştırır
   (kaydedilen modelin gerçekten raporlanan model olduğunu doğrular).
4. Model dosyalarının, verinin ve protokolün SHA-256 özetlerini alır.
5. --confirm verilirse artifacts/freeze.json'u yazar. Bu dosya bir kez yazılır, üzerine yazılamaz.

Kullanım:  python scripts/12_freeze.py             # kuru çalıştırma: hazırlık + doğrulama, dondurma YOK
           python scripts/12_freeze.py --confirm   # dondur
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402
from offai.evaluation.compare import macro_f1_from_pred  # noqa: E402
from offai.evaluation.metrics import multiclass_metrics  # noqa: E402
from offai.evaluation.cascade import cascade_proba  # noqa: E402
from offai.evaluation.operating import binary_macro_f1, val_operating_points  # noqa: E402
from offai.evaluation.locked import LOCKED_SETS, default_predictions, predict_proba, sha256_path  # noqa: E402
from offai.features.embeddings import DEFAULT_EMBED_MODEL, DEFAULT_MAX_SEQ_LENGTH, encode_cached  # noqa: E402
from offai.features.text_features import fit_tfidf, shortcut_features  # noqa: E402
from offai.guard import freeze  # noqa: E402
from offai.models import classical as cm  # noqa: E402
from offai.training.embedding import build as build_emb  # noqa: E402

SEED = 42
TOL_CLASSICAL = 1e-6
TOL_TRANSFORMER = 2e-3  # GPU bf16/TF32 küçük sayısal farklar
TOL_SLM = 0.02          # bf16 çıkarımında skor başına en büyük fark
SLM_ID = "slm_qwen15"


def recorded_macro_f1(jsonl: Path, model: str, seed: int) -> float | None:
    """jsonl'deki (model, seed) için SON kaydın val Macro-F1'i; yoksa None."""
    if not jsonl.exists():
        return None
    found = None
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("model") == model and r.get("seed") == seed:
            found = float(r["metrics"]["macro_f1"])
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()

    if config.FREEZE_FILE.exists():
        sys.exit(f"DUR: {config.FREEZE_FILE} zaten var. Dondurma bir kez yapılır.")
    fin = json.loads((config.RESULTS / "finalists.json").read_text(encoding="utf-8"))
    dl = fin["to_freeze"]["deep_learning"]["model"]
    classical = fin["to_freeze"]["classical"]["model"]
    if classical != "lr":
        sys.exit(f"DUR: Bu betik klasik finalist olarak 'lr' bekliyor, finalists.json: {classical}")

    train, val = load_split("train"), load_split("val")
    y_tr, y_va = train["label"].to_numpy(int), val["label"].to_numpy(int)
    k = len(config.labels())
    mdir = config.ARTIFACTS / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    models: dict[str, dict] = {}

    print("1) Klasik modeller train'de yeniden eğitiliyor...")
    vec, x_tr = fit_tfidf(train["text"])
    lr = cm.fit("lr", cm.build("lr", SEED), x_tr, y_tr)
    joblib.dump({"vectorizer": vec, "model": lr}, mdir / "lr_tfidf.joblib")
    models["lr"] = {"kind": "tfidf_lr", "path": str(mdir / "lr_tfidf.joblib"), "role": "finalist_classical",
                    "recorded": recorded_macro_f1(config.RESULTS / "classical" / "val_metrics.jsonl", "lr", SEED)}

    ibvs_dir = config.RESULTS / "ibvs"
    if (ibvs_dir / "val_metrics.jsonl").exists():
        from offai.features.ibvs import IBVS_VERSION, tfidf_ibvs_features
        print("   lr_ibvs (TF-IDF + IBVS) yeniden eğitiliyor...")
        lr_ibvs = cm.fit("lr", cm.build("lr", SEED), tfidf_ibvs_features(vec, train["text"].tolist()), y_tr)
        joblib.dump({"vectorizer": vec, "model": lr_ibvs}, mdir / "lr_ibvs.joblib")
        models["lr_ibvs"] = {"kind": "tfidf_ibvs_lr", "path": str(mdir / "lr_ibvs.joblib"), "role": "reference",
                             "recorded": recorded_macro_f1(ibvs_dir / "val_metrics.jsonl", "lr_ibvs", SEED)}
        iv = json.loads((ibvs_dir / "ibvs_val.json").read_text(encoding="utf-8"))
        rule_f = mdir / "ibvs_rule.json"
        rule_f.write_text(json.dumps({"version": IBVS_VERSION, "center": iv["rule_center"],
                                      "ibvs_py_sha256": sha256_path(ROOT / "src" / "offai" / "features" / "ibvs.py")},
                                     indent=2), encoding="utf-8")
        models["ibvs_rule"] = {"kind": "ibvs_rule", "path": str(rule_f), "role": "reference_label_free",
                               "binary_only": True, "recorded_binary_f1": iv["rule_binary_f1"]}
    else:
        print("UYARI: results/ibvs yok -> IBVS modelleri EKLENMEYECEK (önce scripts/17_train_ibvs.py).")

    sc = cm.fit("shortcut", cm.build("shortcut", SEED), shortcut_features(train["text"]), y_tr)
    joblib.dump({"model": sc}, mdir / f"shortcut_s{SEED}.joblib")
    models[f"shortcut_s{SEED}"] = {"kind": "shortcut", "path": str(mdir / f"shortcut_s{SEED}.joblib"),
                                   "role": "reference",
                                   "recorded": recorded_macro_f1(config.RESULTS / "classical" / "val_metrics.jsonl",
                                                                 "shortcut", SEED)}

    emb_manifest = json.loads((config.RESULTS / "embedding" / "run_manifest.json").read_text(encoding="utf-8"))
    emb_model = emb_manifest.get("embedding_model", DEFAULT_EMBED_MODEL)
    emb_len = emb_manifest.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH)
    slug = emb_model.split("/")[-1]
    x_emb = encode_cached(train["text"], config.DATA_INTERIM / "embeddings" / f"{slug}_L{emb_len}_train.npy",
                          emb_model, emb_len)
    emb_lr = build_emb("emb_lr", SEED).fit(x_emb, y_tr)
    joblib.dump({"model": emb_lr, "embed_model": emb_model, "max_seq_length": emb_len}, mdir / "emb_lr.joblib")
    models["emb_lr"] = {"kind": "embedding_lr", "path": str(mdir / "emb_lr.joblib"), "role": "reference",
                        "recorded": recorded_macro_f1(config.RESULTS / "embedding" / "val_metrics.jsonl", "emb_lr", SEED)}

    tjson = config.RESULTS / "transformer" / "val_metrics.jsonl"
    for name in sorted({dl, "distilbert"}):
        p = mdir / f"{name}_s{SEED}"
        if not (p / "train_config.json").exists():
            sys.exit(f"DUR: {p} bulunamadı.")
        models[f"{name}_s{SEED}"] = {"kind": "transformer", "path": str(p),
                                     "role": "finalist_dl" if name == dl else "reference",
                                     "recorded": recorded_macro_f1(tjson, name, SEED)}

    slm_file = config.RESULTS / "slm" / "slm_val.json"
    if slm_file.exists():
        from huggingface_hub import snapshot_download

        from offai.models.slm import SLMConfig
        sr = json.loads(slm_file.read_text(encoding="utf-8"))
        slm_path = snapshot_download(sr["slm"]["model_name"], local_files_only=True)
        keys = SLMConfig.__dataclass_fields__.keys()
        models[SLM_ID] = {"kind": "slm_zeroshot", "path": str(slm_path), "role": "reference_label_free",
                          "binary_only": True, "n_params": sr["slm"]["n_params"],
                          "slm_config": {k: sr["slm"][k] for k in keys if k != "model_name"},
                          "hf_model": sr["slm"]["model_name"], "recorded_scores": sr["slm"]["cache"]}
    else:
        print("UYARI: results/slm/slm_val.json yok -> SLM dondurmaya EKLENMEYECEK (önce scripts/15_slm_val.py).")

    ext_file = config.RESULTS / "external" / "protectai_v2.json"
    if ext_file.exists():
        from offai.models.external import download
        er = json.loads(ext_file.read_text(encoding="utf-8"))
        ext_path = download(er["model"], revision=er["revision"], local_only=True)
        models["protectai_v2"] = {"kind": "hf_external", "path": str(ext_path), "role": "external_reference",
                                  "binary_only": True, "hf_model": er["model"], "revision": er["revision"],
                                  "max_len": er["max_len"], "recorded_scores": er["scores"],
                                  "seen_in_training": er["seen_in_training"]}
    else:
        print("UYARI: results/external/protectai_v2.json yok -> ProtectAI v2 EKLENMEYECEK (önce scripts/18_external_val.py).")

    casc_file = config.RESULTS / "cascade" / "cascades_val.json"
    if casc_file.exists():
        cr = json.loads(casc_file.read_text(encoding="utf-8"))
        for cname, c in cr["cascades"].items():
            if c["first"] not in models or c["fallback"] not in models:
                print(f"UYARI: {cname} atlandı (bileşen yok: {c['first']} / {c['fallback']})")
                continue
            models[cname] = {"kind": "cascade", "path": str(casc_file), "role": "cascade",
                             "binary_only": not c["keep_type"], "keep_type": c["keep_type"],
                             "first": c["first"], "fallback": c["fallback"], "band": c["band"],
                             "status": c["status"], "val_fallback_share": c["val"]["fallback_share"],
                             "recorded_binary_f1": c["val"]["binary_macro_f1"],
                             "recorded": c.get("val_macro_f1")}
    else:
        print("UYARI: results/cascade/cascades_val.json yok -> kademeler EKLENMEYECEK (önce scripts/16_cascades_val.py).")

    print("2) Her model val'de yeniden değerlendiriliyor (kayıtlı sonuçla karşılaştırma)...")
    ok_all = True
    emb_val_cache = config.DATA_INTERIM / "embeddings" / f"{slug}_L{emb_len}_val.npy"
    y_bin = (y_va != 0).astype(int)
    val_proba: dict[str, np.ndarray] = {}
    for mid, spec in sorted(models.items(), key=lambda kv: kv[1]["kind"] == "cascade"):
        if spec["kind"] == "cascade":
            fp = val_proba[spec["first"]]
            proba, _ = cascade_proba(1 - fp[:, 0], val_proba[spec["fallback"]], spec["band"]["t_low"],
                                     spec["band"]["t_high"], fp if spec.get("keep_type") else None)
        else:
            if spec["kind"] in ("slm_zeroshot", "hf_external"):
                print(f"   {mid} val'de yeniden skorlanıyor (birkaç dakika)...")
            proba, _ = predict_proba(spec, val["text"].tolist(), embed_cache=emb_val_cache, log=lambda *_: None)
        proba = np.asarray(proba)
        val_proba[mid] = proba
        mm = multiclass_metrics(y_va, proba, config.labels())
        if spec.get("binary_only"):
            now = binary_macro_f1(y_bin, proba.argmax(1) != 0)
            if "recorded_scores" in spec:
                rec = np.load(spec["recorded_scores"])
                diff = float(np.abs(rec - proba[:, 1]).max()) if len(rec) == len(proba) else float("inf")
                ok, rec_txt = diff <= TOL_SLM, f"skor farkı en çok {diff:.4f}"
            else:
                rec = spec["recorded_binary_f1"]
                ok, rec_txt = abs(now - rec) <= TOL_TRANSFORMER, f"kayıtlı {rec:.4f}"
            # Kademeler sert karar verir (0/1 skorlar): eşik taraması ve sıcaklık anlamsız -> yalnızca kendi
            # karar noktalarında raporlanır.
            spec["operating"] = None if spec["kind"] == "cascade" else \
                val_operating_points(y_bin, np.c_[proba[:, 0], 1 - proba[:, 0]])
            label = "ikili Macro-F1"
        else:
            now = macro_f1_from_pred(y_va, proba.argmax(1), k)
            rec = spec["recorded"]
            tol = TOL_TRANSFORMER if spec["kind"] in ("transformer", "cascade") else TOL_CLASSICAL
            ok = rec is not None and abs(now - rec) <= tol
            rec_txt = f"kayıtlı {rec if rec is None else round(rec, 4)}"
            spec["operating"] = None if spec["kind"] == "cascade" else val_operating_points(y_va, proba)
            label = "val Macro-F1"
        ok_all &= ok
        spec["val_macro_f1_recheck"] = now
        spec["val_attack_recall"] = mm["attack_recall"]
        spec["val_benign_false_alarm"] = mm["benign_false_alarm_rate"]
        print(f"   {mid:<20} {spec['role']:<20} {label} şimdi {now:.4f} | {rec_txt} -> {'TAMAM' if ok else 'UYUŞMUYOR'}")
    print("\n   Val çalışma noktaları (eşikler val'de seçildi, dondurulacak):")
    print(f"   {'model':<20} {'TPR@%1':>7} {'TPR@%5':>7} {'TPR@%10':>8} {'ECE':>6} {'ECE(T)':>7} {'T':>5}")
    for mid, spec in models.items():
        op = spec["operating"]
        if op is None:
            continue
        r = op["val_rates_at_fpr"]
        print(f"   {mid:<20} {r['0.01']['tpr']:>7.3f} {r['0.05']['tpr']:>7.3f} {r['0.1']['tpr']:>8.3f} "
              f"{op['calibration']['ece_before']:>6.3f} {op['calibration']['ece_after_crossfit']:>7.3f} "
              f"{op['temperature']:>5.2f}")
    print("   (kademeler sert karar verdiği için bu tabloda yok; kendi karar noktalarında raporlanır)")
    b = next(iter(models.values()))["operating"]
    print(f"   (val'de {b['n_benign']} benign: %1 FPR = en fazla {b['fp_budget_at_fpr']['0.01']} yanlış alarm)")
    if not ok_all:
        print("\nDUR: En az bir model kayıtlı sonucu tutmuyor. Dondurma yapılmadı.")
        return 2

    print("3) Bütünlük özetleri alınıyor...")
    for spec in models.values():
        spec["sha256"] = sha256_path(Path(spec["path"]))
    hashes = {"PROTOKOL.md": sha256_path(ROOT / "PROTOKOL.md"),
              "data/processed/train.parquet": sha256_path(config.DATA_PROCESSED / "train.parquet"),
              "data/processed/val.parquet": sha256_path(config.DATA_PROCESSED / "val.parquet")}
    for name in LOCKED_SETS:  # yalnızca bayt özeti; içerik okunmaz, erişim sayılmaz
        f = config.DATA_LOCKED / f"{name}.parquet"
        if not f.exists():
            sys.exit(f"DUR: kilitli set bulunamadı: {f}")
        hashes[f"data/locked/{f.name}"] = sha256_path(f)

    predictions = default_predictions(classical="lr", dl=f"{dl}_s{SEED}", shortcut=f"shortcut_s{SEED}", emb="emb_lr",
                                      slm=SLM_ID if SLM_ID in models else None,
                                      ibvs="lr_ibvs" if "lr_ibvs" in models else None)
    print("4) Ön kayıtlı tahminler (dondurmaya yazılacak, sonradan değiştirilemez):")
    for pr in predictions:
        print(f"   {pr['id']}: {pr['test']}")

    rule = {"decision": "argmax", "threshold": None,
            "binary_thresholds": "her modelin models[*].operating kaydında (val'de seçildi)", "variant": config.PRIMARY_VARIANT, "seed": SEED,
            "models": models, "hashes": hashes, "predictions": predictions, "finalists_file": fin}
    model_id = f"lr+{dl}_s{SEED}"
    print(f"\nDondurulacak: {model_id} | referanslar: {[m for m, s in models.items() if s['role'] == 'reference']}")
    cand = config.ARTIFACTS / "freeze_candidate.json"
    cand.write_text(json.dumps({"model_id": model_id, "decision_rule": rule}, indent=2, ensure_ascii=False,
                               default=float), encoding="utf-8")
    if not args.confirm:
        print(f"KURU ÇALIŞTIRMA: freeze.json yazılmadı; aday kayıt {cand.name} olarak yazıldı.")
        print("Her şey TAMAM ise --confirm ile tekrar çalıştırın.")
        return 0
    rec = freeze(model_id, rule, note="Aşama 4 öncesi dondurma; kilitli setler her biri bir kez açılacak.")
    print(f"DONDURULDU: {config.FREEZE_FILE} (freeze_id {rec['freeze_id'][:8]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
