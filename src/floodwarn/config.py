"""Configuration loading and project paths.

All tunable decisions live in configs/<basin>.yaml so that a run is fully
described by (code version, config file, raw data snapshot).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

FT_TO_M = 0.3048
ROOT = Path(os.environ.get("FLOODWARN_ROOT", Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class Gauge:
    id: str
    name: str
    river: str
    lat: float
    lon: float
    unit: str                      # unit of the official thresholds: "m" or "ft"
    thresholds: dict               # as published, in `unit`
    upstream: list = field(default_factory=list)
    rain_stations: list = field(default_factory=list)
    threshold_revision: dict | None = None   # previous values + bulletin evidence (Aug 2026 revision)
    def threshold_m(self, level: str) -> float:
        """Official threshold converted to metres."""
        v = float(self.thresholds[level])
        return v * FT_TO_M if self.unit == "ft" else v


@dataclass
class Paths:
    root: Path

    @property
    def data(self) -> Path: return self.root / "data"
    @property
    def raw(self) -> Path: return self.data / "raw"
    @property
    def external(self) -> Path: return self.data / "external"
    @property
    def interim(self) -> Path: return self.data / "interim"
    @property
    def processed(self) -> Path: return self.data / "processed"
    @property
    def models(self) -> Path: return self.root / "models"
    @property
    def outputs(self) -> Path: return self.root / "outputs"
    @property
    def site(self) -> Path: return self.root / "site"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.external, self.interim, self.processed,
                  self.models, self.outputs, self.site):
            p.mkdir(parents=True, exist_ok=True)
        return self


class Config(dict):
    """Thin dict wrapper with typed accessors."""

    path: Path

    @property
    def gauges(self) -> list[Gauge]:
        return [Gauge(**g) for g in self["gauges"]]

    def gauge(self, gid: str) -> Gauge:
        for g in self.gauges:
            if g.id == gid:
                return g
        raise KeyError(gid)

    @property
    def gauge_by_name(self) -> dict[str, Gauge]:
        return {g.name: g for g in self.gauges}

    @property
    def paths(self) -> Paths:
        return Paths(ROOT).ensure()

    @property
    def seed(self) -> int:
        return int(self["models"]["seed"])

    @property
    def horizons(self) -> list[int]:
        return list(self["target"]["horizons"])


def load_config(path: str | Path = "configs/kelani.yaml") -> Config:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as fh:
        cfg = Config(yaml.safe_load(fh))
    cfg.path = path
    return cfg


def set_seeds(seed: int) -> None:
    """Fix every RNG we use so a re-run gives identical numbers."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
