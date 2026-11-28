"""Lap cleaning, fuel model and per-stint feature table."""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

import config

PRERACE_COLS = ["prerace_tmean", "prerace_tmax", "prerace_tmin", "prerace_precip"]


def clean_laps(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep clean, green-flag, dry, representative laps and tag stints."""
    df = raw.copy()
    df = df[df["lap_time"].notna() & df["compound"].isin(config.DRY_COMPOUNDS)]
    df = df[~df["pit_in"] & ~df["pit_out"] & (df["lap"] > 1)]
    df = df[df["track_status"].astype(str).str.fullmatch(r"1+")]      # green flag only
    df = df[df["is_accurate"].astype(bool) & ~df["deleted"].astype(bool)]
    df = df[~(df["rainfall"].fillna(0).astype(float) > 0)]

    df["stint_id"] = (df["year"].astype(str) + "-" + df["round"].astype(str) + "-"
                      + df["driver"] + "-" + df["stint"].astype(int).astype(str))
    # lap age within stint (true gaps retained: removed laps still "age" the tyre)
    first = df.groupby("stint_id")["lap"].transform("min")
    df["age"] = (df["lap"] - first).astype(int)

    med = df.groupby("stint_id")["lap_time"].transform("median")
    df = df[df["lap_time"] <= config.OUTLIER_FACTOR * med]

    n = df.groupby("stint_id")["lap"].transform("count")
    df = df[n >= config.MIN_STINT_LAPS].copy()

    # linear fuel burn: FUEL_START at lap 1 -> 0 at the final lap
    total = df.groupby(["year", "round"])["lap"].transform("max")
    df["fuel"] = config.FUEL_START_KG * (total - df["lap"]) / (total - 1)
    df["lap_fc"] = df["lap_time"] - config.GAMMA_FIXED * df["fuel"]   # fuel-corrected lap time
    return df.reset_index(drop=True)


def build_stint_table(laps: pd.DataFrame, events: pd.DataFrame, gamma: float = config.GAMMA_FIXED) -> pd.DataFrame:
    """One row per stint: robust (Theil-Sen) degradation slope in s/lap + weather features.

    Fuel correction uses `gamma` (s/kg). For a linear fuel burn the slope shifts by gamma*110/(race_laps-1),
    a constant shared by every stint of a race: compound DIFFERENCES within a race do not depend on gamma,
    only absolute levels compared across circuits do. Theil-Sen is used because the SSM also uses a
    robust (heavy-tailed) error model, so the two targets are estimated in the same spirit."""
    laps = laps.assign(lap_fc=laps["lap_time"] - gamma * laps["fuel"])
    rows = []
    for sid, g in laps.groupby("stint_id"):
        if g["age"].nunique() < 4:
            continue
        slope, intercept = theilslopes(g["lap_fc"].values, g["age"].values)[:2]
        ols = np.polyfit(g["age"], g["lap_fc"], 1)[0]
        r = g.iloc[0]
        rows.append({
            "stint_id": sid, "year": r["year"], "round": r["round"], "event": r["event"],
            "location": r["location"], "driver": r["driver"], "compound": r["compound"],
            "compound_idx": config.COMPOUND_IDX[r["compound"]],
            "n_laps": len(g), "start_age": int(g["tyre_life"].iloc[0] - g["age"].iloc[0]) if "tyre_life" in g else 0,
            "deg_rate": slope, "deg_rate_ols": ols, "start_pace": intercept,
            "track_temp": g["track_temp"].mean(), "air_temp": g["air_temp"].mean(),
            "humidity": g["humidity"].mean(), "wind": g["wind"].mean(),
        })
    st = pd.DataFrame(rows)
    keep = [c for c in ["year", "round", "lat", "lon", *PRERACE_COLS, "weather_provider"] if c in events]
    st = st.merge(events[keep], on=["year", "round"], how="left")
    # within-race temperature variation (stints run at different times of day): separates the weather
    # effect from circuit identity, even with a single season of data
    for c in ("track_temp", "air_temp"):
        st[c + "_rel"] = st[c] - st.groupby(["year", "round"])[c].transform("mean")
    st["gamma_used"] = gamma
    st["deg_rate"] = st["deg_rate"].clip(-0.10, 0.40)   # protect models from pathological fits
    return st


def merge_circuit_attributes(st: pd.DataFrame) -> pd.DataFrame:
    """Optional: data/circuit_attributes.csv with a 'location' column plus numeric columns
    (e.g. tyre_stress, abrasiveness, track_length_km). Skipped if the file is absent."""
    f = config.DATA_DIR / "circuit_attributes.csv"
    if f.exists():
        return st.merge(pd.read_csv(f), on="location", how="left")
    return st
