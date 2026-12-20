"""Proje genelinde sabitler: yollar, etiket şemaları, seed'ler."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_LOCKED = DATA_DIR / "locked"

ARTIFACTS = ROOT / "artifacts"
FREEZE_FILE = ARTIFACTS / "freeze.json"
ACCESS_LOG = ARTIFACTS / "test_access_log.jsonl"
RESULTS = ROOT / "results"

# Ana eğitim verisinin hangi Jayavibhav sürümü olduğu Aşama 1 denetiminden sonra
# PROTOKOL.md'de kararlaştırılır ve buraya yazılır: "safety" veya "binary".
PRIMARY_VARIANT = "safety"

LABEL_SCHEMES: dict[str, dict[int, str]] = {
    # jayavibhav/prompt-injection-safety: 2 = doğrudan zararlı istek (jailbreak DEĞİL)
    "safety": {0: "benign", 1: "injection", 2: "harmful_request"},
    # jayavibhav/prompt-injection
    "binary": {0: "benign", 1: "attack"},
    # v3 (post-hoc): Jayavibhav safety + WildJailbreak; 3 = jailbreak (rol yapma / kurala karşı senaryo)
    "safety_jb": {0: "benign", 1: "injection", 2: "harmful_request", 3: "jailbreak"},
}

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)


def labels(variant: str = PRIMARY_VARIANT) -> dict[int, str]:
    return LABEL_SCHEMES[variant]
