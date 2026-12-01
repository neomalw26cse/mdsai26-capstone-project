"""River-level ingestion.

Two sources of the *same* Irrigation Department feed:

* ``arcgis``        – the live public ArcGIS feature service (keeps ~7 days only),
                      queried daily and archived raw so history accumulates.
* ``lk_irrigation`` – a community archive of that feed (hourly, from 2025-11-23),
                      used to back-fill history.

Both are normalised to one tidy hourly table:
    gauge_id | ts (UTC) | level_m | rain_mm | source
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from ..config import FT_TO_M, Config
from ..storage import archive_raw, iter_raw, upsert_table
from ._git import sparse_clone

HOURLY_COLS = ["gauge_id", "ts", "level_m", "rain_mm", "source"]
UA = {"User-Agent": "floodwarn-capstone (academic research; github.com/neomalw26cse)"}


def _norm(name: str) -> str:
    return " ".join(str(name).split()).strip().lower()


def _name_to_gauge(cfg: Config) -> dict:
    return {_norm(g.name): g for g in cfg.gauges}


# --------------------------------------------------------------------- ArcGIS
def _arcgis_query(base: str, layer: str, params: dict, session=None) -> list[dict]:
    """Paged ArcGIS REST query (layer maxRecordCount is 1000)."""
    session = session or requests.Session()
    feats, offset = [], 0
    while True:
        q = {"f": "json", "returnGeometry": "false", "resultOffset": offset,
             "resultRecordCount": 1000, **params}
        r = session.get(f"{base}/{layer}/query", params=q, headers=UA, timeout=60)
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise RuntimeError(f"ArcGIS error: {body['error']}")
        page = body.get("features", [])
        feats.extend(page)
        if not body.get("exceededTransferLimit") or not page:
            return feats
        offset += len(page)


def fetch_arcgis(cfg: Config, now: datetime | None = None, session=None) -> dict:
    """Download the last `lookback_hours` of readings and archive the raw JSON."""
    src = cfg["sources"]["arcgis"]
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(hours=src["lookback_hours"])).strftime("%Y-%m-%d %H:%M:%S")
    names = ",".join("'" + g.name.replace("'", "''") + "'" for g in cfg.gauges)
    feats = _arcgis_query(
        src["base_url"], src["readings_layer"],
        {"where": f"gauge IN ({names}) AND CreationDate >= TIMESTAMP '{since}'",
         "outFields": "gauge,basin,water_level,rain_fall,CreationDate,alertpull,minorpull,majorpull",
         "orderByFields": "CreationDate ASC"}, session)
    payload = {"fetched_at": now.isoformat(), "features": feats}
    archive_raw(cfg.paths.raw, "arcgis", payload, now)
    return payload


def parse_arcgis(cfg: Config, payload: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw ArcGIS payload -> (hourly readings, threshold snapshot)."""
    lookup = _name_to_gauge(cfg)
    rows, thr = [], []
    for f in payload.get("features", []):
        a = f.get("attributes", {})
        g = lookup.get(_norm(a.get("gauge", "")))
        if g is None or a.get("CreationDate") is None:
            continue
        lvl = a.get("water_level")
        if lvl is not None and g.unit == "ft":       # live feed is in the station's own unit
            lvl = float(lvl) * FT_TO_M
        ts = pd.to_datetime(a["CreationDate"], unit="ms", utc=True)
        rows.append((g.id, ts, lvl, a.get("rain_fall"), "arcgis"))
        thr.append((g.id, ts, a.get("alertpull"), a.get("minorpull"), a.get("majorpull")))
    df = pd.DataFrame(rows, columns=HOURLY_COLS)
    th = pd.DataFrame(thr, columns=["gauge_id", "ts", "alert", "minor", "major"])
    return df, th


def check_thresholds(cfg: Config, th: pd.DataFrame) -> list[str]:
    """Assumption check: published thresholds have not changed from the config."""
    msgs = []
    if th.empty:
        return msgs
    latest = th.sort_values("ts").groupby("gauge_id").last()
    for g in cfg.gauges:
        if g.id not in latest.index:
            continue
        for k in ("alert", "minor", "major"):
            v = latest.loc[g.id, k]
            if pd.notna(v) and abs(float(v) - float(g.thresholds[k])) > 1e-6:
                msgs.append(f"{g.name}: {k} threshold changed {g.thresholds[k]} -> {v}")
    return msgs


def load_arcgis_archive(cfg: Config) -> pd.DataFrame:
    frames = [parse_arcgis(cfg, p)[0] for _, p in iter_raw(cfg.paths.raw, "arcgis")]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOURLY_COLS)


# -------------------------------------------------------------- lk_irrigation
def backfill_lk_irrigation(cfg: Config) -> pd.DataFrame:
    src = cfg["sources"]["lk_irrigation"]
    root = sparse_clone(src["repo"], src["branch"], src["path"],
                        cfg.paths.external / "lk_irrigation")
    return parse_lk_irrigation_dir(cfg, root)


import logging
import time

log = logging.getLogger("floodwarn")


def parse_lk_irrigation_dir(cfg: Config, root: Path) -> pd.DataFrame:
    lookup = _name_to_gauge(cfg)
    files = list(root.rglob("*.json"))
    log.info("parsing %d gauge files...", len(files))
    t0 = time.time()
    rows = []
    for i, p in enumerate(files, 1):
        try:
            d = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        g = lookup.get(_norm(d.get("station_name", "")))
        if g is not None and d.get("time_ut") is not None:
            rows.append((g.id, d["time_ut"], d.get("water_level_m"), None, "lk_irrigation"))
        if i % 10000 == 0:
            log.info("  %d / %d files (%.0f s)", i, len(files), time.time() - t0)
    df = pd.DataFrame(rows, columns=HOURLY_COLS)
    df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    return df

# ------------------------------------------------------------------- combined
def hourly_path(cfg: Config) -> Path:
    return cfg.paths.interim / "hourly_levels.parquet"


def update_hourly(cfg: Config, *frames: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True)
    df["level_m"] = pd.to_numeric(df["level_m"], errors="coerce")
    df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce")
    return upsert_table(df, hourly_path(cfg), keys=["gauge_id", "ts", "source"])
