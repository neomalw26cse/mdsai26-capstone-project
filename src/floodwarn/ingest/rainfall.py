"""Rainfall ingestion.

* ``met_stations`` – Department of Meteorology daily weather report (24 h rain
  to 08:30 local), archived as parsed JSON by the weather_lk project (2018-).
* ``open_meteo``   – ERA5-Land reanalysis via the Open-Meteo archive API, on a
  regular grid over the catchment (gap-free; known to under-estimate intense
  orographic rain – see README risks).
* ``chirps``       – CHIRPS v2.0 daily 0.05° grid (yearly NetCDF; large files).

All return a tidy daily table: date | station | lat | lon | rain_mm | source
where `station` is a Met station name or a grid-cell id "g<lat>_<lon>".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..config import Config
from ..storage import archive_raw, upsert_table
from ._git import sparse_clone

RAIN_COLS = ["date", "station", "lat", "lon", "rain_mm", "source"]
MAX_PLAUSIBLE_MM = 600.0   # Sri Lanka's highest recorded daily totals are ~500-550 mm


def rain_path(cfg: Config) -> Path:
    return cfg.paths.interim / "daily_rain.parquet"


# ---------------------------------------------------------------- Met Dept
def backfill_weather_lk(cfg: Config) -> pd.DataFrame:
    src = cfg["sources"]["weather_lk"]
    root = sparse_clone(src["repo"], src["branch"], src["path"], cfg.paths.external / "weather_lk")
    return parse_weather_lk_dir(root)


def parse_weather_lk_dir(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        for w in d.get("weather_list", []):
            rows.append((d["date"], w.get("place"), w.get("lat"), w.get("lng"), w.get("rain"), "met"))
    df = pd.DataFrame(rows, columns=RAIN_COLS)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------- gridded
def grid_points(cfg: Config) -> list[tuple[float, float]]:
    b, step = cfg["catchment_bbox"], float(cfg["grid_step_deg"])
    lats = np.round(np.arange(b["lat_min"], b["lat_max"] + 1e-9, step), 3)
    lons = np.round(np.arange(b["lon_min"], b["lon_max"] + 1e-9, step), 3)
    return [(la, lo) for la in lats for lo in lons]


def fetch_open_meteo(cfg: Config, start: str, end: str, session=None) -> pd.DataFrame:
    """Daily ERA5-Land precipitation for every grid point in the catchment box."""
    src = cfg["sources"]["open_meteo"]
    session = session or requests.Session()
    pts = grid_points(cfg)
    rows = []
    for i in range(0, len(pts), 50):                       # API accepts lists of coordinates
        chunk = pts[i:i + 50]
        params = {"latitude": ",".join(str(p[0]) for p in chunk),
                  "longitude": ",".join(str(p[1]) for p in chunk),
                  "start_date": start, "end_date": end,
                  "daily": "precipitation_sum", "timezone": cfg["basin"]["timezone"],
                  "models": src.get("model", "era5_land")}
        r = session.get(src["archive_url"], params=params, timeout=120)
        r.raise_for_status()
        body = r.json()
        archive_raw(cfg.paths.raw, "open_meteo", {"params": params, "body": body})
        rows.extend(parse_open_meteo(body, chunk))
    return pd.DataFrame(rows, columns=RAIN_COLS)


def parse_open_meteo(body, points, source="open_meteo") -> list[tuple]:
    items = body if isinstance(body, list) else [body]
    rows = []
    for (la, lo), item in zip(points, items):
        d = item["daily"]
        for day, v in zip(d["time"], d["precipitation_sum"]):
            rows.append((pd.Timestamp(day), f"g{la}_{lo}", la, lo, v, source))
    return rows


def fetch_open_meteo_recent(cfg: Config, past_days: int = 10, session=None) -> pd.DataFrame:
    """Near-real-time fill: ERA5-Land lags ~5 days, so the most recent days come
    from the forecast API's `past_days` (model analysis, same grid). Stored as
    source 'open_meteo_nrt' and used only where the reanalysis is missing."""
    src = cfg["sources"]["open_meteo"]
    session = session or requests.Session()
    pts = grid_points(cfg)
    rows = []
    for i in range(0, len(pts), 50):
        chunk = pts[i:i + 50]
        params = {"latitude": ",".join(str(p[0]) for p in chunk),
                  "longitude": ",".join(str(p[1]) for p in chunk),
                  "daily": "precipitation_sum", "past_days": past_days, "forecast_days": 1,
                  "timezone": cfg["basin"]["timezone"]}
        r = session.get(src["forecast_url"], params=params, timeout=120)
        r.raise_for_status()
        body = r.json()
        archive_raw(cfg.paths.raw, "open_meteo_nrt", {"params": params, "body": body})
        rows.extend(parse_open_meteo(body, chunk, "open_meteo_nrt"))
    df = pd.DataFrame(rows, columns=RAIN_COLS)
    today = pd.Timestamp.now(tz=cfg["basin"]["timezone"]).normalize().tz_localize(None)
    return df[df["date"] < today]          # today's total is incomplete


def fetch_forecast(cfg: Config, session=None) -> pd.DataFrame:
    """Next-3-day forecast rainfall for each gauge location (dashboard context only;
    not used as a model feature because no archive of past forecasts is kept)."""
    src = cfg["sources"]["open_meteo"]
    session = session or requests.Session()
    gs = cfg.gauges
    params = {"latitude": ",".join(str(g.lat) for g in gs),
              "longitude": ",".join(str(g.lon) for g in gs),
              "daily": "precipitation_sum", "forecast_days": 4,
              "timezone": cfg["basin"]["timezone"]}
    r = session.get(src["forecast_url"], params=params, timeout=60)
    r.raise_for_status()
    body = r.json()
    archive_raw(cfg.paths.raw, "open_meteo_forecast", body)
    items = body if isinstance(body, list) else [body]
    rows = []
    for g, item in zip(gs, items):
        for day, v in zip(item["daily"]["time"], item["daily"]["precipitation_sum"]):
            rows.append((g.id, pd.Timestamp(day), v))
    return pd.DataFrame(rows, columns=["gauge_id", "date", "fcst_rain_mm"])


def fetch_chirps(cfg: Config, years: list[int]) -> pd.DataFrame:
    """CHIRPS yearly NetCDF (~1.4 GB each at p05) -> catchment-box subset.
    Requires `xarray` and `netCDF4`. Files are cached in data/external/chirps."""
    import xarray as xr
    src = cfg["sources"]["chirps"]
    b = cfg["catchment_bbox"]
    out = []
    for y in years:
        dest = cfg.paths.external / "chirps" / f"chirps_{y}.nc"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(src["url_template"].format(year=y), stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
        ds = xr.open_dataset(dest)
        sub = ds["precip"].sel(latitude=slice(b["lat_min"], b["lat_max"]),
                               longitude=slice(b["lon_min"], b["lon_max"]))
        df = sub.to_dataframe().reset_index().rename(
            columns={"time": "date", "latitude": "lat", "longitude": "lon", "precip": "rain_mm"})
        df["station"] = "c" + df["lat"].round(3).astype(str) + "_" + df["lon"].round(3).astype(str)
        df["source"] = "chirps"
        out.append(df[RAIN_COLS])
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- combined
def update_rain(cfg: Config, *frames: pd.DataFrame) -> pd.DataFrame:
    df = pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True)
    df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce")
    return upsert_table(df, rain_path(cfg), keys=["date", "station", "source"])
