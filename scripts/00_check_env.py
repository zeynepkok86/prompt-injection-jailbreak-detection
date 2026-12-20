"""Ortam raporu: Python, paketler, donanım ve (varsa) GPU.

Kullanım:  python scripts/00_check_env.py
Çıktı ekrana yazılır ve artifacts/env_report_<bilgisayar>.json dosyasına kaydedilir.
Hem ana bilgisayarda hem DistilBERT'in eğitileceği bilgisayarda çalıştırın.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = [
    "numpy", "pandas", "pyarrow", "sklearn", "lightgbm", "xgboost", "scipy",
    "matplotlib", "datasets", "huggingface_hub", "pytest",
    "torch", "transformers", "accelerate", "sentence_transformers",
]


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            out[name] = getattr(mod, "__version__", "kurulu (sürüm yok)")
        except Exception:
            out[name] = None
    return out


def gpu_info() -> dict[str, object]:
    try:
        import torch
    except Exception:
        return {"torch": "kurulu değil"}
    info: dict[str, object] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            name=props.name,
            vram_gb=round(props.total_memory / 1024**3, 2),
            cuda_version=torch.version.cuda,
        )
    return info


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    disk = shutil.disk_usage(root)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu_count": os.cpu_count(),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "packages": package_versions(),
        "gpu": gpu_info(),
    }
    missing_core = [
        p for p in PACKAGES[:11] if report["packages"][p] is None
    ]
    report["missing_core_packages"] = missing_core

    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = root / "artifacts" / f"env_report_{platform.node() or 'unknown'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {out}")
    print("SONUÇ:", "TAMAM" if not missing_core else f"EKSİK paketler: {missing_core}")


if __name__ == "__main__":
    main()
