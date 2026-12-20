"""Kilitli test setleri için kod düzeyinde koruma.

Kurallar (PROTOKOL.md §5):
1. Eğitim/validation kodu kilitli klasördeki bir yolu açamaz  -> assert_not_locked
2. Kilitli sete erişim yalnızca dondurma dosyası varsa mümkün -> open_locked
3. Her dondurmada her kilitli sete bir kez erişilir, erişimler kaydedilir.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from offai import config


class LockedSplitError(RuntimeError):
    """Kilitli bir sete izinsiz erişim denendi."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_within(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def assert_not_locked(path: str | Path, locked_dir: Path = config.DATA_LOCKED) -> Path:
    """Eğitim ve validation kodunun her dosya okumasından önce çağrılır."""
    p = Path(path)
    if _is_within(p, locked_dir):
        raise LockedSplitError(
            f"{p} kilitli klasörde. Eğitim/validation kodu bu dosyayı okuyamaz."
        )
    return p


def freeze(
    model_id: str,
    decision_rule: dict[str, Any],
    *,
    freeze_file: Path = config.FREEZE_FILE,
    note: str = "",
) -> dict[str, Any]:
    """Modeli ve karar kuralını dondurur. Var olan dondurma üzerine yazılmaz."""
    if freeze_file.exists():
        raise FileExistsError(
            f"{freeze_file} zaten var. Yeni dondurma için eskisini gerekçesiyle arşivleyin."
        )
    record = {
        "freeze_id": uuid.uuid4().hex,
        "model_id": model_id,
        "decision_rule": decision_rule,
        "frozen_utc": _now(),
        "note": note,
    }
    freeze_file.parent.mkdir(parents=True, exist_ok=True)
    freeze_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def read_freeze(freeze_file: Path = config.FREEZE_FILE) -> dict[str, Any]:
    if not freeze_file.exists():
        raise LockedSplitError("Dondurma dosyası yok: model ve karar kuralı henüz dondurulmadı.")
    return json.loads(freeze_file.read_text(encoding="utf-8"))


def _previous_accesses(access_log: Path) -> list[dict[str, Any]]:
    if not access_log.exists():
        return []
    lines = access_log.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def open_locked(
    name: str,
    *,
    reason: str,
    locked_dir: Path = config.DATA_LOCKED,
    freeze_file: Path = config.FREEZE_FILE,
    access_log: Path = config.ACCESS_LOG,
    recovery: bool = False,
) -> Path:
    """Kilitli bir setin yolunu döndürür ve erişimi kaydeder.

    Dondurma yoksa veya bu dondurmada bu sete zaten erişildiyse hata verir.
    recovery=True: önceki erişim tahminler kaydedilmeden yarıda kaldıysa (hiç metrik görülmediyse)
    ikinci bir okuma yapılır; erişim günlüğe "recovery": true olarak düşer. Bu dondurmada set başına
    en fazla bir kurtarma yapılabilir. Çağıran, metrik hesaplanmadığını kendisi doğrulamalıdır.
    """
    if not reason.strip():
        raise ValueError("Erişim gerekçesi boş olamaz.")
    frozen = read_freeze(freeze_file)

    path = locked_dir / name
    if not _is_within(path, locked_dir):
        raise LockedSplitError(f"Geçersiz kilitli set adı: {name}")
    if not path.exists():
        raise FileNotFoundError(path)

    prev = [r for r in _previous_accesses(access_log)
            if r["freeze_id"] == frozen["freeze_id"] and r["name"] == name]
    if prev:
        if not recovery:
            raise LockedSplitError(
                f"{name} bu dondurmada ({frozen['freeze_id'][:8]}) zaten "
                f"{prev[0]['accessed_utc']} tarihinde değerlendirildi."
            )
        if any(r.get("recovery") for r in prev):
            raise LockedSplitError(f"{name} için bu dondurmada kurtarma hakkı zaten kullanıldı.")
    elif recovery:
        raise LockedSplitError(f"{name} için kurtarılacak önceki bir erişim yok.")

    access_log.parent.mkdir(parents=True, exist_ok=True)
    with access_log.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "freeze_id": frozen["freeze_id"],
                    "model_id": frozen["model_id"],
                    "name": name,
                    "reason": reason,
                    "accessed_utc": _now(),
                    **({"recovery": True} if recovery else {}),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return path
