"""Aşama 1a: Ham veriyi Hugging Face'ten indirip data/raw/ altına parquet olarak yazar.

Kullanım:  python scripts/01_acquire.py            (var olanları atlar)
           python scripts/01_acquire.py --force    (yeniden indirir)

Revizyonu sabit verilmeyen kaynaklarda indirme anındaki revizyon çözülür ve
data/raw/manifest.json'a yazılır; sonraki indirmeler aynı revizyonu kullanır.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offai import config  # noqa: E402

# klasör: (hf_repo, sabit_revizyon, {dosya_adı: (config, split)})
SOURCES = {
    "jv_safety": ("jayavibhav/prompt-injection-safety", None,
                  {"train": (None, "train"), "test": (None, "test")}),
    "jv_binary": ("jayavibhav/prompt-injection", "a5bd9869c16d22ffebda9fa91a13a759b8669bb6",
                  {"train": (None, "train"), "test": (None, "test")}),
    "promptshield": ("hendzh/PromptShield", "a5234cb1f5cdb256600cab64b8c961195b5e8404",
                     {"test": (None, "test")}),
    "itw": ("TrustAIRLab/in-the-wild-jailbreak-prompts", None,
            {"jailbreak": ("jailbreak_2023_12_25", "train"), "regular": ("regular_2023_12_25", "train")}),
    "deepset": ("deepset/prompt-injections", None, {"train": (None, "train"), "test": (None, "test")}),
    "notinject": ("leolee99/NotInject", None,
                  {s: (None, s) for s in ("NotInject_one", "NotInject_two", "NotInject_three")}),
}

# None: kartla elle karşılaştırın
EXPECTED_ROWS = {
    ("jv_safety", "train"): None,      # literatürde ~50.000 olarak geçiyor
    ("jv_safety", "test"): None,       # literatürde ~10.000 olarak geçiyor
    ("jv_binary", "train"): 261738,    # ekibin 1 Ara 2026 denetimi
    ("jv_binary", "test"): 65416,
    ("promptshield", "test"): 23516,
    ("itw", "jailbreak"): 1405,        # GitHub CSV ile doğrulandı (2 Ara 2026)
    ("itw", "regular"): 13735,
    ("deepset", "train"): None,
    ("deepset", "test"): None,
    ("notinject", "NotInject_one"): 113,
    ("notinject", "NotInject_two"): 113,
    ("notinject", "NotInject_three"): 113,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset
    from huggingface_hub import HfApi

    manifest_path = config.DATA_RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    api = HfApi()

    for folder, (repo, pinned, files) in SOURCES.items():
        entry = manifest.get(folder, {})
        revision = pinned or entry.get("revision") or api.dataset_info(repo).sha
        out_dir = config.DATA_RAW / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        same_rev = entry.get("revision") == revision
        files_meta = entry.get("files", {}) if same_rev else {}

        for fname, (cfg_name, split) in files.items():
            out = out_dir / f"{fname}.parquet"
            if out.exists() and fname in files_meta and not args.force:
                print(f"[atla]   {folder}/{fname}.parquet")
                continue
            print(f"[indir]  {repo}  config={cfg_name}  split={split}  rev={revision[:10]}")
            df = load_dataset(repo, cfg_name, split=split, revision=revision).to_pandas()
            df.to_parquet(out, index=False)
            files_meta[fname] = {"rows": len(df), "columns": list(df.columns), "sha256": sha256(out)}

        manifest[folder] = {
            "repo": repo,
            "revision": revision,
            "acquired_utc": entry.get("acquired_utc") if same_rev and not args.force
            else datetime.now(timezone.utc).isoformat(),
            "files": files_meta,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    problems = []
    print("\n=== DOĞRULAMA: satır sayıları ve sütunlar ===")
    print(f"{'kaynak/dosya':<28}{'satır':>8}{'beklenen':>10}  durum                 sütunlar")
    for folder, entry in manifest.items():
        for fname, meta in entry["files"].items():
            exp = EXPECTED_ROWS.get((folder, fname))
            status = "KARTLA KARŞILAŞTIRIN" if exp is None else ("TAMAM" if exp == meta["rows"] else "FARKLI")
            if status == "FARKLI":
                problems.append(f"{folder}/{fname}: {meta['rows']} != {exp}")
            print(f"{folder + '/' + fname:<28}{meta['rows']:>8}{str(exp):>10}  {status:<22}{meta['columns']}")
        print(f"   revizyon: {entry['revision']}")
    print("\nSONUÇ:", "TAMAM" if not problems else f"KONTROL EDİN -> {problems}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
