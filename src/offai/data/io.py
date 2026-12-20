"""Eğitim ve validation verisini okumanın tek yolu."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from offai import config
from offai.guard import LockedSplitError, assert_not_locked

ALLOWED = {"train", "val", "train_v2", "hn_test", "train_v3", "val_v3", "jb_test", "train_v4", "val_v4", "tc_test"}  # v2: genişletilmiş eğitim + yeni benign test


def load_split(
    name: str,
    processed_dir: Path = config.DATA_PROCESSED,
    locked_dir: Path = config.DATA_LOCKED,
) -> pd.DataFrame:
    if name not in ALLOWED:
        raise LockedSplitError(
            f"'{name}' eğitim/validation seti değil. Kilitli setler yalnızca guard.open_locked ile açılır."
        )
    path = assert_not_locked(processed_dir / f"{name}.parquet", locked_dir)
    return pd.read_parquet(path)
