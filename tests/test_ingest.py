import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from floodwarn.config import FT_TO_M
from floodwarn.ingest import bulletins, gauges, rainfall


def test_parse_arcgis_converts_feet_and_snapshots_thresholds(cfg):
    payload = {"features": [
        {"attributes": {"gauge": "Nagalagam Street", "water_level": 8.0, "rain_fall": 0,
                        "CreationDate": 1764572400000, "alertpull": 4, "minorpull": 5, "majorpull": 7}},
        {"attributes": {"gauge": "Hanwella ", "water_level": 9.78, "rain_fall": 12.5,
                        "CreationDate": 1764572400000, "alertpull": 6.5, "minorpull": 7.5, "majorpull": 10}},
        {"attributes": {"gauge": "Somewhere Else", "water_level": 1, "CreationDate": 1764572400000}}]}
    df, th = gauges.parse_arcgis(cfg, payload)
    assert set(df.gauge_id) == {"nagalagam", "hanwella"}
    assert np.isclose(df[df.gauge_id == "nagalagam"].level_m.iloc[0], 8.0 * FT_TO_M)
    msgs = gauges.check_thresholds(cfg, th)
    assert msgs == ["Hanwella: major threshold changed 9.5 -> 10"]


def test_parse_lk_irrigation(cfg, tmp_path):
    d = tmp_path / "x" / "hanwella-station"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"station_name": "Hanwella", "time_ut": 1764441504,
                                          "water_level_m": 10.95}))
    df = gauges.parse_lk_irrigation_dir(cfg, tmp_path)
    assert df.iloc[0].gauge_id == "hanwella" and df.iloc[0].level_m == 10.95


def test_parse_open_meteo():
    body = [{"daily": {"time": ["2026-01-01", "2026-01-02"], "precipitation_sum": [1.0, None]}}]
    rows = rainfall.parse_open_meteo(body, [(6.9, 80.1)])
    assert rows[0][1] == "g6.9_80.1" and rows[1][4] is None


def test_bulletin_parser(cfg):
    # Layout modelled on the Irrigation Dept 'Water level & Rainfall' bulletin (test fixture text).
    text = """Water level & Rainfall 2025.11.30 at 12.00 Noon
Kelani Ganga Hanwella m 6.5 7.5 9.5 9.12 9.78 Rising Major Flood
Kelani Ganga Nagalagam Street ft 4.0 5.0 7.0 7.6 8.1 Rising Major Flood
Kelani Ganga Kithulgala m 3.0 4.0 6.0 2.10 Falling Normal"""
    df = bulletins.parse_water_level_bulletin(cfg, text)
    assert df.date.iloc[0] == pd.Timestamp("2025-11-30")
    r = df.set_index("gauge_id")
    assert r.loc["hanwella", "level_reported"] == 9.78 and r.loc["hanwella", "status"] == "major"
    assert r.loc["kithulgala", "status"] == "normal"


