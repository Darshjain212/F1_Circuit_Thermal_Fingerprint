"""F1 Circuit Thermal Fingerprint - full pipeline.

    python main.py --demo                       # offline synthetic test run (no internet needed)
    python main.py                              # current-season calendar (config.DEFAULT_YEARS)
    python main.py --years 2024 2025 2026       # more history = better circuit/temperature estimates
    python main.py --years 2026 --max-races 3 --skip-ssm
"""
import argparse
from datetime import date

import pandas as pd

import config
import dashboard
import features
import ml_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=config.DEFAULT_YEARS)
    ap.add_argument("--rounds", nargs="+", type=int, help="only these round numbers")
    ap.add_argument("--max-races", type=int, help="limit races per year (quick tests)")
    ap.add_argument("--weather", default="auto", choices=["auto", "open-meteo", "openweather"])
    ap.add_argument("--obs-dist", default=config.SSM_OBS_DIST, choices=["normal", "studentt", "skewnormal"])
    ap.add_argument("--draws", type=int, default=config.SSM_DRAWS)
    ap.add_argument("--skip-ssm", action="store_true", help="skip the (slower) Bayesian part")
    ap.add_argument("--source", default="auto", choices=["auto", "fastf1", "openf1"],
                    help="auto = FastF1, falling back to OpenF1 if F1 timing server blocks you")
    ap.add_argument("--demo", action="store_true", help="use synthetic data, no network")
    a = ap.parse_args()

    # 1) data ---------------------------------------------------------------
    next_ev = None
    if a.demo:
        import synthetic
        events, raw = synthetic.make()
        comp = pd.DataFrame()
        next_ev = events.iloc[0].copy()
        next_ev["race_date"] = pd.Timestamp(date.today()) + pd.Timedelta(days=10)
    else:
        import data_loader
        events, raw, comp = data_loader.collect(a.years, a.rounds, a.max_races, a.weather, a.source)
        if raw.empty:
            raise SystemExit("No races loaded. Run `python diagnose.py` first, then: pip install -U fastf1, "
                         "delete the cache/ folder, and retry with e.g. --years 2025 --max-races 2.")
        sch = pd.concat([data_loader.get_schedule(y, a.source) for y in sorted(set(a.years) | {date.today().year})])
        next_ev = data_loader.next_event(sch, a.weather)

    # 2) features -----------------------------------------------------------
    laps = features.clean_laps(raw)
    stints = features.merge_circuit_attributes(features.build_stint_table(laps, events))
    gamma_used = config.GAMMA_FIXED
    laps.to_csv(config.OUT_DIR / "clean_laps.csv", index=False)
    stints.to_csv(config.OUT_DIR / "stint_table.csv", index=False)
    if len(comp):
        comp.to_csv(config.OUT_DIR / "weather_provider_comparison.csv", index=False)
    print(f"\nClean laps: {len(laps):,} | stints: {len(stints):,} | circuits: {stints['location'].nunique()}")

    # 3) Bayesian SSM -------------------------------------------------------
    ssm = None
    if not a.skip_ssm:
        import ssm_model
        print("\nFitting Bayesian state-space models per circuit ...")
        ssm = ssm_model.fit_all(laps, obs_dist=a.obs_dist, draws=a.draws)
        ssm.to_csv(config.OUT_DIR / "circuit_fingerprint_ssm.csv", index=False)
        if len(ssm):
            # one shared fuel coefficient for the ML target, taken from the SSM (stint-weighted mean)
            gamma_used = float((ssm["gamma"] * ssm["n_stints"]).sum() / ssm["n_stints"].sum())
            print(f"\nSSM fuel coefficient: pooled {gamma_used:.4f} s/kg (per circuit {ssm['gamma'].min():.4f}"
                  f" to {ssm['gamma'].max():.4f}; fixed default was {config.GAMMA_FIXED}). Re-deriving the ML "
                  "target with the pooled value so both models use the same fuel correction.")
            stints = features.merge_circuit_attributes(features.build_stint_table(laps, events, gamma=gamma_used))
            stints.to_csv(config.OUT_DIR / "stint_table.csv", index=False)
        cols = ["location", "nu_SOFT", "nu_MEDIUM", "nu_HARD", "b_temp", "rhat_max"]
        print(ssm[[c for c in cols if c in ssm]].round(4).to_string(index=False))

    if ssm is None or not len(ssm):
        print(f"\nNote: SSM skipped, so the ML target uses the fixed fuel coefficient {gamma_used} s/kg.")

    # 4) Model comparison + forecast -----------------------------------------
    print("\nComparing degradation models (baseline / ridge / gradient boosting) ...")
    models, feats, metrics, cv, imp = ml_model.train(stints)
    if metrics:
        m = metrics["all_mae"]
        print(f"  CV MAE (s/lap, grouped by race): baseline {m['baseline']:.4f} | ridge {m['ridge']:.4f} | "
              f"gbm {m['hgb']:.4f}  -> using '{metrics['chosen']}' (R2 {metrics['cv_r2']:.2f}, "
              f"{metrics['n_stints']} stints, {metrics['n_races']} races)")
        if metrics["chosen"] == "baseline":
            print("  Note: no ML model beat the compound-average baseline on unseen races. "
                  "Add more seasons (--years 2023 2024 2025) so circuit/temperature effects become learnable.")
    imp.to_csv(config.OUT_DIR / "feature_importance.csv", header=["importance"])
    forecast = None
    if next_ev is not None:
        forecast = ml_model.predict_next_race(next_ev, stints, models, feats)
        forecast.to_csv(config.OUT_DIR / "next_race_forecast.csv", index=False)
        print("\nNext race forecast:\n", forecast.round(4).to_string(index=False))

    # 5) dashboard ----------------------------------------------------------
    p = dashboard.build(stints, ssm, cv, imp, forecast, comp, metrics, config.OUT_DIR / "dashboard.html")
    print(f"\nDone. Open: {p}")


if __name__ == "__main__":
    main()
