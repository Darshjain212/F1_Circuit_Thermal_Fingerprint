"""Fallback data source: OpenF1 (https://api.openf1.org) - free, no API key, plain HTTPS.
Used automatically when FastF1's F1 live-timing server refuses the connection (HTTP 403).
Produces exactly the same raw lap schema as data_loader.load_race_laps."""
import time

import numpy as np
import pandas as pd
import requests

import config

BASE = "https://api.openf1.org/v1"
_last = [0.0]


def _get(endpoint: str, **params) -> list:
    """GET with throttling (free tier ~30 requests / 10 s) and patient retries on 429 / 5xx / timeouts."""
    for attempt in range(8):
        wait = 0.7 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=60,
                             headers={"User-Agent": "f1-circuit-fingerprint/1.0"})
        except requests.RequestException:
            time.sleep(min(2 ** attempt, 30))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(3 * 2 ** attempt, 60))
            continue
        if r.status_code == 404:          # OpenF1 returns 404 when the filter matches nothing
            return []
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"OpenF1 rate limit / error on {endpoint} (just rerun: finished races are cached)")


def get_schedule(year: int) -> pd.DataFrame:
    rows = _get("sessions", year=year, session_name="Race")
    if not rows:
        return pd.DataFrame(columns=["year", "round", "event", "location", "country", "race_date", "session_key"])
    df = pd.DataFrame(rows).sort_values("date_start").reset_index(drop=True)
    return pd.DataFrame({
        "year": year, "round": np.arange(1, len(df) + 1),
        "event": df["country_name"].astype(str) + " GP",
        "location": df["location"], "country": df["country_name"],
        "race_date": pd.to_datetime(df["date_start"], utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize(),
        "session_key": df["session_key"].astype(int),
    })


def _safety_car_laps(rc: pd.DataFrame, last_lap: int) -> set:
    """Laps run under SC / VSC, from race-control messages."""
    laps, start = set(), None
    if rc.empty or "message" not in rc:
        return laps
    rc = rc.assign(date=pd.to_datetime(rc["date"], utc=True, format="ISO8601", errors="coerce")).sort_values("date")
    for _, m in rc.iterrows():
        msg = str(m.get("message", "")).upper()
        lap = m.get("lap_number")
        if pd.isna(lap) or "SAFETY CAR" not in msg:
            continue
        lap = int(lap)
        if "DEPLOYED" in msg and start is None:
            start = lap
        elif start is not None and ("IN THIS LAP" in msg or "ENDING" in msg or "CLEAR" in msg):
            laps.update(range(start, lap + 2))
            start = None
    if start is not None:
        laps.update(range(start, last_lap + 1))
    return laps


def build_raw(year, rnd, event, location, laps, stints, weather, rc, drivers) -> pd.DataFrame:
    """Pure transformation (no network) - easy to unit-test."""
    laps = pd.DataFrame(laps)
    if laps.empty:
        raise RuntimeError("OpenF1 returned 0 laps for this session")
    stints = pd.DataFrame(stints)
    if stints.empty:
        raise RuntimeError("OpenF1 returned no stints (tyre data) for this session")
    acr = {d["driver_number"]: d.get("name_acronym", str(d["driver_number"])) for d in drivers}

    # map every lap to its stint (compound, tyre age, pit-in flag)
    recs = []
    for st in stints.itertuples():
        if pd.isna(st.lap_start) or pd.isna(st.lap_end):
            continue
        for lap in range(int(st.lap_start), int(st.lap_end) + 1):
            recs.append((st.driver_number, lap, int(st.stint_number), str(st.compound).upper(),
                         int(st.tyre_age_at_start or 0) + (lap - int(st.lap_start)) + 1))
    sm = pd.DataFrame(recs, columns=["driver_number", "lap_number", "stint", "compound", "tyre_life"])
    last_stint = stints.groupby("driver_number")["stint_number"].max().to_dict()
    lap_end = stints.set_index(["driver_number", "stint_number"])["lap_end"].to_dict()

    df = laps.merge(sm, on=["driver_number", "lap_number"], how="inner")
    df["pit_in"] = [(d, s) in lap_end and s != last_stint[d] and l == lap_end[(d, s)]
                    for d, s, l in zip(df["driver_number"], df["stint"], df["lap_number"])]
    df["pit_out"] = df["is_pit_out_lap"].fillna(False).astype(bool) if "is_pit_out_lap" in df else False

    last_lap = int(df["lap_number"].max())
    sc = _safety_car_laps(pd.DataFrame(rc), last_lap)
    df["track_status"] = np.where(df["lap_number"].isin(sc), "4", "1")

    # per-lap weather: latest sample at or before the lap start
    w = pd.DataFrame(weather)
    for c in ("air_temperature", "track_temperature", "humidity", "wind_speed", "rainfall"):
        df[c] = np.nan
    if not w.empty and "date_start" in df:
        w["date"] = pd.to_datetime(w["date"], utc=True, format="ISO8601")
        df["_t"] = pd.to_datetime(df["date_start"], utc=True, format="ISO8601")
        left = df.dropna(subset=["_t"]).sort_values("_t")
        wc = [c for c in ("air_temperature", "track_temperature", "humidity", "wind_speed", "rainfall") if c in w]
        m = pd.merge_asof(left[["_t"]].reset_index(), w.sort_values("date")[["date"] + wc],
                          left_on="_t", right_on="date", direction="backward").set_index("index")
        for c in wc:
            df.loc[m.index, c] = m[c]
        for c in wc:                                   # laps before the first sample: use session mean
            df[c] = df[c].fillna(w[c].astype(float).mean())
    elif not w.empty:
        for c in ("air_temperature", "track_temperature", "humidity", "wind_speed", "rainfall"):
            if c in w:
                df[c] = w[c].astype(float).mean()

    return pd.DataFrame({
        "year": year, "round": rnd, "event": event, "location": location,
        "driver": df["driver_number"].map(acr), "lap": df["lap_number"],
        "lap_time": pd.to_numeric(df["lap_duration"], errors="coerce"),
        "stint": df["stint"], "compound": df["compound"], "tyre_life": df["tyre_life"],
        "track_status": df["track_status"], "pit_in": df["pit_in"], "pit_out": df["pit_out"],
        "is_accurate": pd.to_numeric(df["lap_duration"], errors="coerce").notna(), "deleted": False,
        "rainfall": df["rainfall"], "air_temp": df["air_temperature"],
        "track_temp": df["track_temperature"], "humidity": df["humidity"], "wind": df["wind_speed"],
    })


def load_race_laps(year, rnd, event, location, session_key) -> pd.DataFrame:
    f = config.DATA_DIR / f"raw_openf1_{year}_{rnd:02d}.csv"
    if f.exists():
        return pd.read_csv(f)
    k = int(session_key)
    df = build_raw(year, rnd, event, location,
                   _get("laps", session_key=k), _get("stints", session_key=k),
                   _get("weather", session_key=k), _get("race_control", session_key=k),
                   _get("drivers", session_key=k))
    df.to_csv(f, index=False)
    return df
