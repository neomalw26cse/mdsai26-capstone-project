"""Raw archive + columnar (Parquet) storage helpers.

Raw responses are written once, gzip-compressed, under
data/raw/<source>/<YYYY-MM-DD>/<HHMMSS>.json.gz and never modified, so any
processed table can be rebuilt from them.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def archive_raw(raw_dir: Path, source: str, payload, when: datetime | None = None) -> Path:
    when = when or datetime.now(timezone.utc)
    out = raw_dir / source / when.strftime("%Y-%m-%d") / f"{when.strftime('%H%M%S')}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return out


def iter_raw(raw_dir: Path, source: str):
    for p in sorted((raw_dir / source).glob("*/*.json.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            yield p, json.load(fh)


def write_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def upsert_table(new: pd.DataFrame, path: Path, keys: list[str]) -> pd.DataFrame:
    """Append rows, keeping the latest version of each key (idempotent re-runs)."""
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset=keys, keep="last").sort_values(keys).reset_index(drop=True)
    write_table(new, path)
    return new
