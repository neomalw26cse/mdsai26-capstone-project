"""Event labels from text: Irrigation Department water-level bulletins, DMC
situation reports and the DesInventar disaster database.

Gauge exceedances in the hourly record are the *primary* labels. Text sources
are used to (a) validate those labels and (b) extend the event list to years
before the hourly archive begins (e.g. 2016, 2018, 2024 Kelani floods), where
they can be used for qualitative case studies.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..config import Config

STATUS_PATTERNS = [
    ("major", re.compile(r"\bmajor\s*flood", re.I)),
    ("minor", re.compile(r"\bminor\s*flood", re.I)),
    ("alert", re.compile(r"\balert\b", re.I)),
    ("normal", re.compile(r"\bnormal\b", re.I)),
]
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3})?)(?![\w.])")
DATE_PATTERNS = [
    re.compile(r"(\d{4})[./-](\d{1,2})[./-](\d{1,2})"),             # 2025.11.30
    re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})"),             # 30/11/2025
]


def extract_date(text: str) -> pd.Timestamp | None:
    for i, pat in enumerate(DATE_PATTERNS):
        m = pat.search(text)
        if m:
            y, mo, d = (m.group(1), m.group(2), m.group(3)) if i == 0 else (m.group(3), m.group(2), m.group(1))
            try:
                return pd.Timestamp(int(y), int(mo), int(d))
            except ValueError:
                continue
    return None


def parse_water_level_bulletin(cfg: Config, text: str, report_date=None) -> pd.DataFrame:
    """Parse one 'Islandwide Water Level & Rainfall Situation' bulletin (text
    extracted from the PDF). For each configured gauge, take the line mentioning
    it, read the status keyword and the reported level.

    Bulletin rows list: unit, alert, minor, major thresholds, then the current
    level(s). We drop numbers equal to the published thresholds and take the
    last remaining number as the most recent reading.
    """
    report_date = pd.Timestamp(report_date) if report_date is not None else extract_date(text)
    rows = []
    for line in text.splitlines():
        low = line.lower()
        for g in cfg.gauges:
            if g.name.lower() not in low:
                continue
            status = next((s for s, pat in STATUS_PATTERNS if pat.search(line)), None)
            after = line[low.index(g.name.lower()) + len(g.name):]
            nums = [float(x) for x in NUM.findall(after)]
            thr = {float(v) for v in g.thresholds.values()}
            readings = [x for x in nums if x not in thr]
            level = readings[-1] if readings else None
            if level is None and status is None:
                continue
            rows.append({"date": report_date, "gauge_id": g.id, "level_reported": level,
                         "unit": g.unit, "status": status, "line": line.strip()})
    return pd.DataFrame(rows)


def parse_bulletin_pdf(cfg: Config, pdf_path: Path) -> pd.DataFrame:
    import pdfplumber   # optional dependency
    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return parse_water_level_bulletin(cfg, text)


# DesInventar ----------------------------------------------------------------
KELANI_DISTRICTS = {"colombo", "gampaha", "kegalle", "ratnapura", "nuwara eliya"}


def load_desinventar(csv_path: Path, districts=KELANI_DISTRICTS) -> pd.DataFrame:
    """Load a DesInventar export (desinventar.net, country 'lka') and keep flood
    records in the basin's districts. Column names vary between exports, so we
    match them loosely."""
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    ev = cols.get("event") or cols.get("evento")
    dist = cols.get("district") or cols.get("level1") or cols.get("name1")
    date_c = cols.get("date") or cols.get("fechano")
    out = df[[date_c, ev, dist]].copy()
    out.columns = ["date", "event", "district"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[out["event"].str.contains("flood", case=False, na=False)]
    out = out[out["district"].str.lower().str.strip().isin(districts)]
    return out.dropna(subset=["date"]).reset_index(drop=True)
