from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import floodwarn.config as fc

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Real Kelani config, but all outputs go to a temporary directory."""
    monkeypatch.setattr(fc, "ROOT", tmp_path)
    c = fc.load_config(REPO / "configs" / "kelani.yaml")
    return c


def hourly_series(gauge_id, values, start="2026-01-01 00:00", source="test"):
    ts = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"gauge_id": gauge_id, "ts": ts, "level_m": values,
                         "rain_mm": np.nan, "source": source})
