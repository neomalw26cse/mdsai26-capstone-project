"""Command-line entry point:  python -m floodwarn <command> [--config configs/kelani.yaml]

  backfill     clone the gauge + Met rainfall archives; optionally Open-Meteo / CHIRPS history
  ingest       daily: live ArcGIS readings, latest rainfall, rain forecast (archived raw)
  build        QC -> daily -> features + labels -> data/processed/
  evaluate     hold-out + rolling-origin experiments -> outputs/eval/
  casestudies  event replays -> outputs/case_studies/
  train        fit the production model -> models/production.joblib
  score        score the latest day, write dashboard, process alerts
  all          backfill + build + evaluate + casestudies + train + score (one-command re-run)
  daily        ingest + build + score (what the scheduled job runs)
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from datetime import date, timedelta

import pandas as pd

from .config import load_config, set_seeds

log = logging.getLogger("floodwarn")


def cmd_backfill(cfg, args):
    from .ingest import gauges as ig, rainfall as ir
    h = ig.backfill_lk_irrigation(cfg)
    ig.update_hourly(cfg, h)
    log.info("gauge archive: %d hourly readings", len(h))
    r = ir.backfill_weather_lk(cfg)
    frames = [r]
    log.info("Met Dept rainfall: %d station-days", len(r))
    if not args.skip_gridded:
        start = args.rain_start or "2021-01-01"
        try:
            om = ir.fetch_open_meteo(cfg, start, str(date.today() - timedelta(days=6)))
            frames.append(om); log.info("Open-Meteo ERA5-Land: %d cell-days", len(om))
        except Exception as e:  # network-restricted environments
            log.warning("Open-Meteo backfill failed (%s); continuing with station rainfall only", e)
    if args.chirps_years:
        frames.append(ir.fetch_chirps(cfg, args.chirps_years))
    ir.update_rain(cfg, *frames)


def cmd_ingest(cfg, args):
    from .ingest import gauges as ig, rainfall as ir
    try:
        payload = ig.fetch_arcgis(cfg)
        df, th = ig.parse_arcgis(cfg, payload)
        ig.update_hourly(cfg, df)
        for m in ig.check_thresholds(cfg, th):
            log.warning("ASSUMPTION CHECK: %s", m)
        log.info("ArcGIS: %d readings", len(df))
    except Exception as e:
        log.warning("ArcGIS fetch failed (%s); falling back to the community archive", e)
        ig.update_hourly(cfg, ig.backfill_lk_irrigation(cfg))
    frames = []
    try:
        frames.append(ir.backfill_weather_lk(cfg))
    except Exception as e:
        log.warning("weather_lk refresh failed: %s", e)
    try:
        frames.append(ir.fetch_open_meteo(cfg, str(date.today() - timedelta(days=45)),
                                          str(date.today() - timedelta(days=1))))
    except Exception as e:
        log.warning("Open-Meteo recent rain failed: %s", e)
    try:
        frames.append(ir.fetch_open_meteo_recent(cfg))
    except Exception as e:
        log.warning("Open-Meteo near-real-time rain failed: %s", e)
    if frames:
        ir.update_rain(cfg, *frames)
    try:
        fc = ir.fetch_forecast(cfg)
        fc.to_parquet(cfg.paths.interim / "rain_forecast.parquet", index=False)
    except Exception as e:
        log.warning("rain forecast failed: %s", e)


def cmd_build(cfg, args):
    from .pipeline import build
    out = build(cfg)
    log.info("panel %s, %d events", out["panel"].shape, len(out["events"]))
    print(out["qc"].to_string(index=False))


def cmd_evaluate(cfg, args):
    from . import evaluate as E
    from .pipeline import load_panel
    panel, events = load_panel(cfg)
    models = args.models.split(",") if args.models else None
    base = cfg.paths.outputs / "eval"
    if args.mode in ("holdout", "both"):
        r = E.run_holdout(cfg, panel, events, models=models, out_dir=base / "holdout")
        print("\nHOLD-OUT", r["split"]); print(E.summary_table(r["metrics"]).round(3).to_string(index=False))
        print("\n(onset subset: gauge not already above minor level)")
        print(E.summary_table(r["metrics"], subset="onset").round(3).to_string(index=False))
        _ablation(cfg, panel, base)
    if args.mode in ("rolling", "both"):
        r = E.run_rolling(cfg, panel, events, models=models, out_dir=base / "rolling")
        print("\nROLLING ORIGIN (pooled out-of-sample)")
        print(E.summary_table(r["metrics"]).round(3).to_string(index=False))


def _ablation(cfg, panel, base):
    """Feature-group ablation for LightGBM on the hold-out split."""
    from .evaluate import holdout_split
    from .metrics import evaluate
    from .models.ml import GBMModel
    from .dataset import FEATURE_GROUPS
    train, val, test = holdout_split(cfg, panel)
    tr, va, te = (d.dropna(subset=["y"]) for d in (train, val, test))
    rows = []
    for name, groups in [("all", None)] + [(f"-{g}", [x for x in FEATURE_GROUPS if x != g]) for g in FEATURE_GROUPS]:
        m = GBMModel(cfg, groups).fit(tr, "y", va)
        rows.append({"features": name, **{k: v for k, v in evaluate(te["y"], m.predict_proba(te), 0.5).items()
                                          if k in ("pr_auc", "brier")}})
    ab = pd.DataFrame(rows)
    ab.to_csv(base / "holdout" / "ablation_lgbm.csv", index=False)
    print("\nABLATION (LightGBM, hold-out test):"); print(ab.round(3).to_string(index=False))


def cmd_casestudies(cfg, args):
    from .casestudy import run_case_studies
    from .pipeline import load_panel
    panel, events = load_panel(cfg)
    s = run_case_studies(cfg, panel, events, cfg.paths.outputs / "case_studies")
    print(s.to_string(index=False))


def cmd_train(cfg, args):
    from .pipeline import load_panel, train_final
    panel, _ = load_panel(cfg)
    b = train_final(cfg, panel)
    log.info("production model trained through %s", b["trained_through"])


def cmd_score(cfg, args):
    import json
    from . import alerts, dashboard
    from .pipeline import load_panel, score
    panel, _ = load_panel(cfg)
    fc_path = cfg.paths.interim / "rain_forecast.parquet"
    fc = pd.read_parquet(fc_path) if fc_path.exists() else None
    if args.as_of:
        out = score(cfg, panel, as_of=args.as_of)
        latest = json.loads((cfg.paths.outputs / f"replay_{args.as_of}.json").read_text())
        (cfg.paths.site / f"replay-{args.as_of}.html").write_text(dashboard.render(cfg, latest), encoding="utf-8")
        print(out[["gauge", "issue_date", "status_now", "p_y", "warning_level"]].to_string(index=False))
        return
    out = score(cfg, panel, forecast_rain=fc)
    latest = json.loads((cfg.paths.outputs / "latest.json").read_text())
    dashboard.write(cfg, latest, _eval_html(cfg))
    acts = alerts.process_alerts(cfg, latest["gauges"], send=args.send)
    print(out[["gauge", "issue_date", "latest_level_unit", "unit", "status_now", "p_y", "warning_level"]]
          .to_string(index=False))
    for a in acts:
        log.info("alert %s: %s", a["gauge_id"], a["action"])
    log.info("dashboard: %s", cfg.paths.site / "index.html")


def _eval_html(cfg) -> str:
    p = cfg.paths.outputs / "eval" / "rolling" / "metrics.csv"
    if not p.exists():
        return ""
    m = pd.read_csv(p)
    m = m[(m.subset == "all")]
    rows = "".join(f"<tr><td>{r.model}</td><td>{r.pr_auc:.3f}</td><td>{r.csi:.3f}</td><td>{r.pod:.2f}</td>"
                   f"<td>{r.far:.2f}</td></tr>" for r in m.itertuples())
    return ("<h3 style='font-size:14px;margin:18px 0 6px'>How good is it? (rolling-origin, out-of-sample)</h3>"
            "<table><thead><tr><th>Model</th><th>PR-AUC</th><th>CSI</th><th>POD</th><th>FAR</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def cmd_all(cfg, args):
    if not args.no_backfill:
        cmd_backfill(cfg, args)
    for f in (cmd_build, cmd_evaluate, cmd_casestudies, cmd_train, cmd_score):
        f(cfg, args)


def cmd_daily(cfg, args):
    for f in (cmd_ingest, cmd_build, cmd_score):
        f(cfg, args)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="floodwarn", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["backfill", "ingest", "build", "evaluate", "casestudies",
                                        "train", "score", "all", "daily"])
    ap.add_argument("--config", default="configs/kelani.yaml")
    ap.add_argument("--mode", default="both", choices=["holdout", "rolling", "both"])
    ap.add_argument("--models", help="comma list, e.g. rule,lgbm")
    ap.add_argument("--send", action="store_true", help="actually e-mail alerts (needs SMTP_* env vars)")
    ap.add_argument("--rain-start", help="start date for Open-Meteo backfill (YYYY-MM-DD)")
    ap.add_argument("--skip-gridded", action="store_true", help="station rainfall only")
    ap.add_argument("--chirps-years", type=int, nargs="*", default=[])
    ap.add_argument("--no-backfill", action="store_true")
    ap.add_argument("--as-of", help="score: replay the dashboard for a past date (YYYY-MM-DD); no alerts sent")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = load_config(args.config)
    set_seeds(cfg.seed)
    globals()[f"cmd_{args.command}"](cfg, args)


if __name__ == "__main__":
    main()
