"""Pulls the season calendar + race laps from FastF1 and attaches pre-race weather."""
from datetime import date

import pandas as pd

import config
import weather as wx


def get_schedule(year: int, source: str = "auto") -> pd.DataFrame:
    """Season calendar. source: fastf1 | openf1 | auto (fastf1, fall back to openf1)."""
    import openf1_loader
    if source == "openf1":
        return openf1_loader.get_schedule(year)
    try:
        sch = _fastf1_schedule(year)
        if len(sch):
            return sch
        raise RuntimeError("empty schedule")
    except Exception as e:
        if source == "fastf1":
            raise
        print(f"   FastF1 schedule unavailable ({type(e).__name__}); using OpenF1 calendar for {year}")
        return openf1_loader.get_schedule(year)


def _fastf1_schedule(year: int) -> pd.DataFrame:
    import fastf1
    fastf1.Cache.enable_cache(str(config.CACHE_DIR))
    sch = fastf1.get_event_schedule(year, include_testing=False)
    race_col = "Session5DateUtc" if "Session5DateUtc" in sch else "EventDate"
    out = pd.DataFrame({
        "year": year,
        "round": sch["RoundNumber"].astype(int),
        "event": sch["EventName"],
        "location": sch["Location"],
        "country": sch["Country"],
        "race_date": pd.to_datetime(sch[race_col]).dt.tz_localize(None).dt.normalize(),
    })
    return out.reset_index(drop=True)


def load_race_laps(year: int, rnd: int, event: str, location: str) -> pd.DataFrame:
    """Raw race laps (one row per lap) incl. per-lap weather. Cached as csv."""
    f = config.DATA_DIR / f"raw_{year}_{rnd:02d}.csv"
    if f.exists():
        return pd.read_csv(f)
    import fastf1
    fastf1.Cache.enable_cache(str(config.CACHE_DIR))
    ses = fastf1.get_session(year, rnd, "R")
    ses.load(laps=True, telemetry=False, weather=True, messages=False)
    try:
        laps = ses.laps.reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(
            "FastF1 could not fetch timing data for this session. Usually: outdated fastf1 "
            "(run: pip install -U fastf1), no access to livetiming.formula1.com / api.jolpi.ca "
            "(VPN, firewall, proxy), or the season is not available yet. Run: python diagnose.py") from e
    if laps.empty:
        raise RuntimeError("FastF1 returned 0 laps for this session")
    try:
        w = laps.get_weather_data().reset_index(drop=True)
    except Exception:
        w = pd.DataFrame(index=laps.index)
    wm = ses.weather_data.mean(numeric_only=True)
    def wcol(name):
        return w[name] if name in w else wm.get(name, float("nan"))
    df = pd.DataFrame({
        "year": year, "round": rnd, "event": event, "location": location,
        "driver": laps["Driver"], "lap": laps["LapNumber"],
        "lap_time": laps["LapTime"].dt.total_seconds(),
        "stint": laps["Stint"], "compound": laps["Compound"], "tyre_life": laps["TyreLife"],
        "track_status": laps["TrackStatus"].astype(str),
        "pit_in": laps["PitInTime"].notna(), "pit_out": laps["PitOutTime"].notna(),
        "is_accurate": laps["IsAccurate"].fillna(False),
        "deleted": laps["Deleted"].fillna(False) if "Deleted" in laps else False,
        "rainfall": wcol("Rainfall"), "air_temp": wcol("AirTemp"),
        "track_temp": wcol("TrackTemp"), "humidity": wcol("Humidity"), "wind": wcol("WindSpeed"),
    })
    df.to_csv(f, index=False)
    return df


def collect(years, rounds=None, max_races=None, weather_provider="auto", source="auto"):
    """Returns (events_df with pre-race weather, raw_laps_df, provider_comparison_df).
    source: fastf1 | openf1 | auto (try FastF1, switch to OpenF1 if F1's timing server refuses us)."""
    import openf1_loader
    events, laps, comp = [], [], []
    today = pd.Timestamp(date.today())
    use_openf1 = source == "openf1"
    for yr in years:
        sch = get_schedule(yr, "openf1" if use_openf1 else source)
        done = sch[sch["race_date"] < today]
        if rounds:
            done = done[done["round"].isin(rounds)]
        if max_races:
            done = done.head(max_races)
        for _, ev in done.iterrows():
            print(f"[{yr} R{ev['round']:02d}] {ev['event']} ({ev['location']})  via {'OpenF1' if use_openf1 else 'FastF1'}")
            rnd = int(ev["round"])
            df = None
            if not use_openf1:
                try:
                    df = load_race_laps(yr, rnd, ev["event"], ev["location"])
                except Exception as e:
                    print(f"   FastF1 load failed: {type(e).__name__}: {str(e)[:120]}")
                    if source == "fastf1":
                        continue
                    print("   -> switching to OpenF1 for the rest of the run")
                    use_openf1 = True
                    sch = openf1_loader.get_schedule(yr)       # round numbers/session keys come from OpenF1
                    m = sch[sch["race_date"] == ev["race_date"]]
                    if m.empty:
                        continue
                    ev = m.iloc[0]
                    rnd = int(ev["round"])
            if use_openf1:
                if "session_key" not in ev or pd.isna(ev.get("session_key")):
                    m = openf1_loader.get_schedule(yr)
                    m = m[m["race_date"] == ev["race_date"]]
                    if m.empty:
                        continue
                    ev = m.iloc[0]
                    rnd = int(ev["round"])
                try:
                    df = openf1_loader.load_race_laps(yr, rnd, ev["event"], ev["location"], ev["session_key"])
                except Exception as e:
                    print(f"   OpenF1 load failed: {type(e).__name__}: {str(e)[:120]}")
                    continue
            laps.append(df)
            events.append(_attach_weather(ev, weather_provider, comp))
    ev_df = pd.DataFrame(events)
    return ev_df, (pd.concat(laps, ignore_index=True) if laps else pd.DataFrame()), pd.DataFrame(comp)


def _attach_weather(ev, provider, comp_log):
    d = ev.to_dict()
    ll = wx.coords_for(ev["location"], ev["country"])
    d["lat"], d["lon"] = ll if ll else (float("nan"), float("nan"))
    if ll:
        best, allres = wx.get_prerace_weather(ll[0], ll[1], ev["race_date"], provider)
        for s in allres:
            comp_log.append({"year": ev["year"], "round": ev["round"], "event": ev["event"], **s,
                             "chosen": s["provider"] == best.get("provider")})
        d.update({k: v for k, v in best.items() if k.startswith("prerace_")})
        d["weather_provider"] = best.get("provider")
    return d


def next_event(years_schedule: pd.DataFrame, weather_provider="auto"):
    """First race on/after today in the given schedule, with coordinates + pre-race weather."""
    up = years_schedule[years_schedule["race_date"] >= pd.Timestamp(date.today())]
    if up.empty:
        return None
    return pd.Series(_attach_weather(up.iloc[0], weather_provider, []))
