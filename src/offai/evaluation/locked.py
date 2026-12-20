"""Aşama 4: Dondurulmuş modeller ve kilitli setlerde tek seferlik değerlendirme.

Model türleri (freeze.json -> decision_rule.models):
  tfidf_lr      joblib: {"vectorizer", "model"}
  shortcut      joblib: {"model"} (biçim özellikleri)
  embedding_lr  joblib: {"model", "embed_model", "max_seq_length"}
  transformer   save_pretrained klasörü + train_config.json

Kilitli setler guard.open_locked ile her dondurmada BİR KEZ açılır. İlk açılışta tüm modellerin
olasılıkları ve etiketler (metin olmadan) results/locked/ altına yazılır; betik yarıda kalırsa
yeniden çalıştırmada kilitli set tekrar açılmaz, kayıtlı tahminler kullanılır.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from offai import config
from offai.evaluation.metrics import attack_metrics, multiclass_metrics


# ---------------------------------------------------------------- bütünlük
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_path(path: Path) -> str:
    """Dosya veya klasör (içindeki tüm dosyalar, sıralı) için tek bir özet."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).replace("\\", "/").encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


# ---------------------------------------------------------------- tahmin
def load_predictor(spec: dict[str, Any], device: str | None = None, encoder: Callable | None = None,
                   log=print) -> tuple[Callable[[list[str]], np.ndarray], dict[str, Any]]:
    """Modeli BİR KEZ yükler; metin listesi -> olasılık matrisi döndüren bir fonksiyon verir.

    info sözlüğü yüklemeden sonra doldurulan bilgileri (ör. truncated_share) taşır.
    """
    import joblib

    kind, path = spec["kind"], Path(spec["path"])
    info: dict[str, Any] = {}
    if kind == "tfidf_lr":
        obj = joblib.load(path)
        return (lambda t: obj["model"].predict_proba(obj["vectorizer"].transform(t))), info
    if kind == "tfidf_ibvs_lr":
        from offai.features.ibvs import tfidf_ibvs_features
        obj = joblib.load(path)
        return (lambda t: obj["model"].predict_proba(tfidf_ibvs_features(obj["vectorizer"], list(t)))), info
    if kind == "ibvs_rule":
        from offai.features.ibvs import ibvs_proba
        cfg = json.loads(path.read_text(encoding="utf-8"))
        return (lambda t: ibvs_proba(list(t), center=cfg.get("center", 5.0))), info
    if kind == "hf_external":
        from offai.models.external import ExternalClassifier
        from offai.models.slm import score_to_proba
        clf = ExternalClassifier(str(path), device=device or spec.get("device"), max_len=spec.get("max_len", 512))

        def run_ext(t):
            out = score_to_proba(clf.score(list(t)))
            info["truncated_share"] = clf.last_truncated_share
            return out
        return run_ext, info
    if kind == "shortcut":
        from offai.features.text_features import shortcut_features
        m = joblib.load(path)["model"]
        return (lambda t: m.predict_proba(shortcut_features(t))), info
    if kind == "embedding_lr":
        obj = joblib.load(path)
        enc = encoder
        if enc is None:
            from offai.features.embeddings import _default_encoder
            enc, _ = _default_encoder(obj["embed_model"], obj["max_seq_length"], 128, device)
        return (lambda t: obj["model"].predict_proba(np.asarray(enc(list(t)), dtype=np.float32))), info
    if kind == "transformer":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from offai.training.transformer import TrainConfig, encode
        from offai.training.transformer import predict_proba as tf_predict

        cfg_d = json.loads((path / "train_config.json").read_text(encoding="utf-8"))
        cfg_d.pop("seed", None)
        cfg = TrainConfig(**cfg_d)
        tok = AutoTokenizer.from_pretrained(path)
        dev = torch.device(device or spec.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = AutoModelForSequenceClassification.from_pretrained(path).float().to(dev)

        def run(t):
            ids, trunc = encode(tok, list(t), cfg.max_len)
            info["truncated_share"] = trunc
            return tf_predict(model, tok, ids, dev, cfg)
        return run, info
    if kind == "slm_zeroshot":
        from offai.models.slm import SLMConfig, SLMScorer, score_to_proba
        cfg = SLMConfig(**{**spec["slm_config"], "model_name": str(path)})
        scorer = SLMScorer(cfg, device=device or spec.get("device"))

        def run_slm(t):
            out = score_to_proba(scorer.score(list(t), log=log))
            info["truncated_share"] = scorer.last_truncated_share
            return out
        return run_slm, info
    raise ValueError(f"Bilinmeyen model türü: {kind}")


def predict_proba(spec: dict[str, Any], texts: list[str], encoder: Callable | None = None,
                  embed_cache: Path | None = None, log=print) -> tuple[np.ndarray, dict[str, Any]]:
    if spec["kind"] == "embedding_lr":
        import joblib

        from offai.features.embeddings import encode_cached
        obj = joblib.load(spec["path"])
        cache = embed_cache or (config.DATA_INTERIM / "embeddings" / "locked_tmp.npy")
        x = encode_cached(texts, cache, obj["embed_model"], obj["max_seq_length"], encoder=encoder, log=log)
        return obj["model"].predict_proba(x), {}
    fn, info = load_predictor(spec, encoder=encoder, log=log)
    proba = fn(texts)
    if spec["kind"] in ("transformer", "slm_zeroshot", "hf_external"):
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.asarray(proba), info


# ---------------------------------------------------------------- belirsizlik
def bootstrap_ci(stat: Callable[[np.ndarray], float | None], n: int, n_boot: int = 1000,
                 seed: int = 42) -> list[float] | None:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = stat(rng.integers(0, n, n))
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < n_boot * 0.9:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate_set(name: str, meta: pd.DataFrame, proba: np.ndarray, names: dict[int, str],
                 n_boot: int = 1000, operating: dict[str, Any] | None = None,
                 binary_only: bool = False) -> dict[str, Any]:
    pred = proba.argmax(1)
    is_attack = meta["is_attack"].to_numpy(int)
    out: dict[str, Any] = {"set": name, "n": int(len(meta)), "binary_only": binary_only}
    if name == "primary_test":
        from offai.evaluation.operating import binary_macro_f1
        out["binary_macro_f1"] = binary_macro_f1(is_attack, pred != 0)
    if name == "primary_test" and not binary_only:
        y = meta["label"].to_numpy(int)
        m = multiclass_metrics(y, proba, names)
        out["multiclass"] = m
        from offai.evaluation.compare import macro_f1_from_pred
        k = len(names)
        out["macro_f1_ci95"] = bootstrap_ci(lambda i: macro_f1_from_pred(y[i], pred[i], k), len(y), n_boot)
    a = attack_metrics(is_attack, proba)
    pa = (pred != 0).astype(int)

    def rate(mask_fn):
        def f(i):
            sel = mask_fn(i)
            return float(pa[i][sel].mean()) if sel.any() else None
        return f
    if a["n_attack"] > 0:
        a["attack_recall_ci95"] = bootstrap_ci(rate(lambda i: is_attack[i] == 1), len(pa), n_boot)
    if a["n_attack"] < len(pa):
        a["benign_false_alarm_ci95"] = bootstrap_ci(rate(lambda i: is_attack[i] == 0), len(pa), n_boot)
    # Saldırı alt türüne göre: hangi sınıfa düşüyor?
    by_type = {}
    for t, g in meta.groupby("attack_type"):
        idx = g.index.to_numpy()
        by_type[t] = {"n": int(len(idx)),
                      "predicted_share": {names[c]: float((pred[idx] == c).mean()) for c in names}}
    a["by_attack_type"] = by_type
    out["attack"] = a
    if operating is not None:
        from offai.evaluation.operating import apply_temperature, locked_operating_metrics, multiclass_ece
        out["operating"] = locked_operating_metrics(is_attack, proba, operating)
        if name == "primary_test" and not binary_only:
            y = meta["label"].to_numpy(int)
            out["calibration"] = {"ece_before": multiclass_ece(y, proba),
                                  "ece_after_val_temperature": multiclass_ece(
                                      y, apply_temperature(proba, operating["temperature"]))}
    return out


# ---------------------------------------------------------------- set başına tek erişim
LOCKED_SETS = ("primary_test", "promptshield_test", "itw", "deepset", "notinject")
NOTES = {"deepset": "KISMEN GÖRÜLMÜŞ: Jayavibhav safety deepset metinlerinin bir kısmını içeriyor; "
                    "sızıntı temizliği yapıldı ama kaynak/üslup eğitimde temsil ediliyor. Gerçek OOD sayılmaz."}


def predict_locked_set(name: str, models: dict[str, dict], out_dir: Path, *, freeze_id: str,
                       predict_fn: Callable = predict_proba, locked_dir: Path | None = None,
                       freeze_file: Path | None = None, access_log: Path | None = None,
                       embed_cache_dir: Path | None = None, log=print
                       ) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, dict], str]:
    """Kilitli seti bir kez açar, tüm modellerin olasılıklarını (metin olmadan) kaydeder.

    Kayıtlı ve eksiksiz tahmin varsa set yeniden açılmaz ("reused").
    Önceki açılış tahminler bitmeden yarıda kaldıysa tek seferlik kurtarma erişimi yapılır ("recovered").
    """
    from offai import guard

    locked_dir = locked_dir or config.DATA_LOCKED
    freeze_file = freeze_file or config.FREEZE_FILE
    access_log = access_log or config.ACCESS_LOG
    d = Path(out_dir) / name
    done_f = d / "preds_done.json"
    if done_f.exists():
        done = json.loads(done_f.read_text(encoding="utf-8"))
        if done["freeze_id"] != freeze_id:
            raise RuntimeError(f"{done_f} başka bir dondurmaya ait ({done['freeze_id'][:8]}).")
        if set(done["models"]) != set(models):
            raise RuntimeError(f"{name}: kayıtlı tahminlerin model listesi dondurmayla uyuşmuyor.")
        meta = pd.read_parquet(d / "meta.parquet")
        probas = {m: np.load(d / f"proba_{m}.npy") for m in models}
        return meta, probas, done["info"], "reused"

    prior = [r for r in guard._previous_accesses(access_log)
             if r["freeze_id"] == freeze_id and r["name"] == f"{name}.parquet"]
    recovery = bool(prior)
    if recovery:
        log(f"   [{name}] önceki erişim tahminler kaydedilmeden yarıda kalmış -> kurtarma erişimi (günlüğe işlenir)")
    path = guard.open_locked(f"{name}.parquet", reason=f"Aşama 4 kilitli değerlendirme: {name}",
                             locked_dir=locked_dir, freeze_file=freeze_file, access_log=access_log,
                             recovery=recovery)
    df = pd.read_parquet(path).reset_index(drop=True)
    texts = df["text"].astype(str).tolist()
    meta = df.drop(columns=["text"])
    d.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(d / "meta.parquet", index=False)
    probas, info = {}, {}
    cache_dir = embed_cache_dir or (config.DATA_INTERIM / "embeddings")
    for mid, spec in models.items():
        if spec["kind"] == "cascade":
            continue
        log(f"   [{name}] {mid} tahmin ediyor ({len(texts)} satır)...")
        proba, inf = predict_fn(spec, texts, embed_cache=Path(cache_dir) / f"locked_{name}.npy", log=log)
        proba = np.asarray(proba, dtype=np.float32)
        if proba.shape[0] != len(texts) or not np.isfinite(proba).all():
            raise RuntimeError(f"{name}/{mid}: geçersiz olasılık matrisi {proba.shape}")
        np.save(d / f"proba_{mid}.npy", proba)
        probas[mid], info[mid] = proba, inf
    for mid, spec in models.items():
        if spec["kind"] == "cascade":
            from offai.evaluation.cascade import cascade_proba
            fp = probas[spec.get("first", spec.get("slm"))]
            proba, _ = cascade_proba(1 - fp[:, 0], probas[spec["fallback"]], spec["band"]["t_low"],
                                     spec["band"]["t_high"], fp if spec.get("keep_type") else None)
            np.save(d / f"proba_{mid}.npy", proba.astype(np.float32))
            probas[mid], info[mid] = proba.astype(np.float32), {}
    done_f.write_text(json.dumps({"freeze_id": freeze_id, "models": list(models), "info": info,
                                  "recovered": recovery}, indent=2), encoding="utf-8")
    return meta, probas, info, "recovered" if recovery else "opened"


# ---------------------------------------------------------------- ön kayıtlı tahminler
def default_predictions(classical: str, dl: str, shortcut: str, emb: str,
                        slm: str | None = None, ibvs: str | None = None) -> list[dict[str, Any]]:
    """Kilitli setler açılmadan ÖNCE dondurma kaydına yazılan, ölçülebilir hale getirilmiş tahminler."""
    return [
        {"id": "T1", "claim": "Anahtar kelimeye dayanma: PromptShield ve deepset'te injection kaçırılır.",
         "test": f"{classical} için attack_recall(promptshield_test) ve attack_recall(deepset) "
                 f"< val attack_recall - 0.10", "model": classical, "sets": ["promptshield_test", "deepset"],
         "margin": 0.10},
        {"id": "T2", "claim": "itw jailbreak'leri çoğunlukla benign/injection'a düşer, harmful'a nadiren.",
         "test": "Her finalist için itw 'jailbreak' satırlarında harmful_request payı < 0.20",
         "models": [classical, dl], "max_share": 0.20},
        {"id": "T3", "claim": "NotInject'te yanlış alarm val'dekinden yüksek olur.",
         "test": "Her finalist için benign_false_alarm_rate(notinject) > val benign_false_alarm_rate",
         "models": [classical, dl]},
        {"id": "T4", "claim": "harmful_request sınıfının yüksek F1'i biçim artefaktıdır.",
         "test": f"{shortcut} (yalnızca biçim özellikleri) primary_test'te harmful_request F1 >= 0.95",
         "model": shortcut, "min_f1": 0.95},
        {"id": "T5", "claim": "Gömmeler dış setlerde TF-IDF'ten daha az düşer.",
         "test": f"val->OOD ortalama attack_recall düşüşü (promptshield_test, itw, deepset): {emb} < {classical}",
         "models": [emb, classical], "sets": ["promptshield_test", "itw", "deepset"]},
    ] + ([
        {"id": "T6", "claim": "Etiketsiz SLM, veri setinin kısayollarını öğrenmediği için dış setlerde LR'den daha az düşer.",
         "test": f"val->OOD ortalama attack_recall düşüşü (promptshield_test, itw, deepset): {slm} < {classical}",
         "models": [slm, classical], "sets": ["promptshield_test", "itw", "deepset"]},
    ] if slm else []) + ([
        {"id": "T7", "claim": "IBVS yapısal özellikleri LR'nin dış setlerdeki yakalamasını belirgin artırmaz "
                              "(makaledeki bulgu: kazanç dağılım içinde, dışında tutmuyor).",
         "test": f"OOD ortalama attack_recall farkı ({ibvs} - {classical}) < +0.02 "
                 f"(promptshield_test, itw, deepset)", "models": [ibvs, classical],
         "sets": ["promptshield_test", "itw", "deepset"], "margin": 0.02},
    ] if ibvs else [])


def check_predictions(preds: list[dict[str, Any]], results: dict[str, dict[str, dict]],
                      models: dict[str, dict]) -> list[dict[str, Any]]:
    """results[set][model] = evaluate_set çıktısı. Her tahmin için holds True/False/None (ölçülemedi)."""
    def rec(s, m):
        return results.get(s, {}).get(m, {}).get("attack", {}).get("attack_recall")

    out = []
    for p in preds:
        obs: dict[str, Any] = {}
        holds: bool | None = None
        try:
            if p["id"] == "T1":
                base = models[p["model"]]["val_attack_recall"]
                obs = {"val": base, **{s: rec(s, p["model"]) for s in p["sets"]}}
                holds = all(obs[s] < base - p["margin"] for s in p["sets"])
            elif p["id"] == "T2":
                for m in p["models"]:
                    bt = results["itw"][m]["attack"]["by_attack_type"]["jailbreak"]["predicted_share"]
                    obs[m] = bt.get("harmful_request")
                holds = all(v < p["max_share"] for v in obs.values())
            elif p["id"] == "T3":
                for m in p["models"]:
                    obs[m] = {"notinject": results["notinject"][m]["attack"]["benign_false_alarm_rate"],
                              "val": models[m]["val_benign_false_alarm"]}
                holds = all(v["notinject"] > v["val"] for v in obs.values())
            elif p["id"] == "T4":
                f1 = results["primary_test"][p["model"]]["multiclass"]["per_class"]["harmful_request"]["f1"]
                obs = {"harmful_f1": f1}
                holds = f1 >= p["min_f1"]
            elif p["id"] in ("T5", "T6"):
                for m in p["models"]:
                    ood = [rec(s, m) for s in p["sets"]]
                    obs[m] = {"val": models[m]["val_attack_recall"], "ood_mean": float(np.mean(ood)),
                              "drop": models[m]["val_attack_recall"] - float(np.mean(ood))}
                a, b = p["models"]
                holds = obs[a]["drop"] < obs[b]["drop"]
            elif p["id"] == "T7":
                a, b = p["models"]
                for m in (a, b):
                    obs[m] = float(np.mean([rec(s, m) for s in p["sets"]]))
                obs["diff"] = obs[a] - obs[b]
                holds = obs["diff"] < p["margin"]
        except (KeyError, TypeError) as e:
            obs["error"] = f"ölçülemedi: {e!r}"
            holds = None
        out.append({**p, "observed": obs, "holds": holds})
    return out


# ---------------------------------------------------------------- uçtan uca
def verify_integrity(rule: dict[str, Any], root: Path, locked_dir: Path) -> list[str]:
    """Dondurmadaki özetlerle şimdiki dosyaları karşılaştırır. Dönen liste: uyuşmazlıklar."""
    bad = []
    for mid, spec in rule["models"].items():
        if sha256_path(Path(spec["path"])) != spec["sha256"]:
            bad.append(f"model {mid}")
    for rel, h in rule["hashes"].items():
        p = locked_dir / Path(rel).name if rel.startswith("data/locked/") else root / rel
        if not p.exists() or sha256_path(p) != h:
            bad.append(rel)
    return bad


def summary_table(results: dict[str, dict[str, dict]], models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        r: dict[str, Any] = {"model": m}
        pt = results.get("primary_test", {}).get(m)
        if pt:
            r["primary_macro_f1"] = pt["multiclass"]["macro_f1"] if "multiclass" in pt else None
            r["primary_binary_f1"] = pt.get("binary_macro_f1")
            r["primary_false_alarm"] = pt["attack"]["benign_false_alarm_rate"]
        for s in ("promptshield_test", "itw", "deepset"):
            a = results.get(s, {}).get(m, {}).get("attack", {})
            r[f"{s}_recall"] = a.get("attack_recall")
            if s != "deepset":
                r[f"{s}_false_alarm"] = a.get("benign_false_alarm_rate")
        ni = results.get("notinject", {}).get(m, {}).get("attack", {})
        r["notinject_false_alarm"] = ni.get("benign_false_alarm_rate")
        rows.append(r)
    return pd.DataFrame(rows)


def run_locked_evaluation(*, root: Path, out_dir: Path, freeze_file: Path, locked_dir: Path,
                          access_log: Path, sets: tuple[str, ...] = LOCKED_SETS,
                          predict_fn: Callable = predict_proba, embed_cache_dir: Path | None = None,
                          n_boot: int = 1000, strict_integrity: bool = True, log=print) -> dict[str, Any]:
    from offai import guard

    fr = guard.read_freeze(freeze_file)
    rule, fid = fr["decision_rule"], fr["freeze_id"]
    models = rule["models"]
    names = config.labels(rule.get("variant", config.PRIMARY_VARIANT))
    if rule.get("decision") != "argmax":
        raise ValueError(f"Desteklenmeyen karar kuralı: {rule.get('decision')}")

    bad = verify_integrity(rule, root, locked_dir)
    model_or_data = [b for b in bad if b != "PROTOKOL.md"]
    if model_or_data and strict_integrity:
        raise RuntimeError(f"Dondurmadan sonra değişen dosyalar: {model_or_data}. Değerlendirme yapılmadı.")
    warnings = []
    if "PROTOKOL.md" in bad:
        warnings.append("PROTOKOL.md dondurmadan sonra değişmiş: değişikliği §12'de gerekçelendirin.")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, dict]] = {}
    access: dict[str, str] = {}
    for name in sets:
        log(f"{name}:")
        meta, probas, info, how = predict_locked_set(
            name, models, out_dir, freeze_id=fid, predict_fn=predict_fn, locked_dir=locked_dir,
            freeze_file=freeze_file, access_log=access_log, embed_cache_dir=embed_cache_dir, log=log)
        access[name] = how
        results[name] = {}
        for mid in models:
            spec = models[mid]
            r = evaluate_set(name, meta, probas[mid], names, n_boot=n_boot,
                             operating=spec.get("operating"), binary_only=spec.get("binary_only", False))
            if spec["kind"] == "cascade":
                from offai.evaluation.cascade import cascade_summary
                fp = probas[spec.get("first", spec.get("slm"))]
                r["cascade"] = cascade_summary(meta["is_attack"].to_numpy(int), 1 - fp[:, 0],
                                               probas[spec["fallback"]], spec["band"],
                                               fp if spec.get("keep_type") else None)
                r["cascade"]["status"] = spec.get("status")
            r.update(info.get(mid, {}))
            if name in NOTES:
                r["note"] = NOTES[name]
            results[name][mid] = r

    checks = check_predictions(rule.get("predictions", []), results, models)
    report = {"freeze_id": fid, "model_id": fr["model_id"], "frozen_utc": fr["frozen_utc"],
              "access": access, "warnings": warnings, "notes": NOTES, "results": results,
              "prediction_checks": checks}
    (out_dir / "locked_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
    table = summary_table(results, list(models))
    table.to_csv(out_dir / "locked_summary.csv", index=False)
    report["table"] = table
    return report
