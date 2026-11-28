"""Pre-race weather (the 1-2 weeks before a race) from two providers.

* Open-Meteo   : free, no API key (archive API for old dates, forecast API for recent/future).
* OpenWeather  : optional, needs OPENWEATHER_API_KEY (One Call 3.0 "day_summary").

`get_prerace_weather` fetches both, scores them on richness (coverage x variables) and
returns the richer one, along with a comparison row so you can see why.
"""
import json
import hashlib
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

import config

TIMEOUT = 30


# ---------------------------------------------------------------- coordinates
def coords_for(location: str, country: str = ""):
    key = f"{location} {country}".lower()
    for frag, ll in config.CIRCUIT_COORDS.items():
        if frag in key:
            return ll
    try:  # fallback: free geocoder
        r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": location, "count": 1}, timeout=TIMEOUT).json()
        if r.get("results"):
            return r["results"][0]["latitude"], r["results"][0]["longitude"]
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- caching
def _cached(url, params, headers=None):
    tag = hashlib.md5((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    f = config.CACHE_DIR / "weather" / f"{tag}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    f.write_text(json.dumps(data))
    return data


# ---------------------------------------------------------------- providers
def open_meteo(lat, lon, start: date, end: date) -> pd.DataFrame:
    """Daily temps/precip/humidity/wind. Archive lags ~5 days, so recent windows use the forecast API."""
    recent = end > date.today() - timedelta(days=6)
    url = ("https://api.open-meteo.com/v1/forecast" if recent
           else "https://archive-api.open-meteo.com/v1/archive")
    params = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(),
              "end_date": end.isoformat(), "timezone": "UTC",
              "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,"
                       "precipitation_sum,wind_speed_10m_max"}
    d = _cached(url, params)["daily"]
    return pd.DataFrame({"date": d["time"], "tmax": d["temperature_2m_max"],
                         "tmin": d["temperature_2m_min"], "tmean": d["temperature_2m_mean"],
                         "precip": d["precipitation_sum"], "wind": d["wind_speed_10m_max"]})


def openweather(lat, lon, start: date, end: date) -> pd.DataFrame:
    if not config.OPENWEATHER_API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY not set")
    rows, d = [], start
    while d <= end:
        j = _cached("https://api.openweathermap.org/data/3.0/onecall/day_summary",
                    {"lat": lat, "lon": lon, "date": d.isoformat(), "units": "metric",
                     "appid": config.OPENWEATHER_API_KEY})
        t = j.get("temperature", {})
        rows.append({"date": d.isoformat(), "tmax": t.get("max"), "tmin": t.get("min"),
                     "tmean": np.nanmean([t.get(k) for k in ("morning", "afternoon", "evening", "night")]
                                         if t else [np.nan]),
                     "precip": j.get("precipitation", {}).get("total"),
                     "wind": j.get("wind", {}).get("max", {}).get("speed"),
                     "humidity": j.get("humidity", {}).get("afternoon")})
        d += timedelta(days=1)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summarising
def _summarise(df: pd.DataFrame, provider: str) -> dict:
    cols = ["tmax", "tmin", "tmean", "precip", "wind", "humidity"]
    present = [c for c in cols if c in df and df[c].notna().any()]
    coverage = float(df[present].notna().mean().mean()) if present else 0.0
    return {"provider": provider, "prerace_tmean": df["tmean"].astype(float).mean(),
            "prerace_tmax": df["tmax"].astype(float).mean(),
            "prerace_tmin": df["tmin"].astype(float).mean(),
            "prerace_precip": df["precip"].astype(float).sum(),
            "n_vars": len(present), "coverage": coverage,
            "richness": coverage * len(present)}


def get_prerace_weather(lat, lon, race_date, provider="auto", days=config.PRE_RACE_DAYS):
    """Returns (chosen_summary_dict, list_of_all_summaries)."""
    race_date = pd.Timestamp(race_date).date()
    end, start = race_date - timedelta(days=1), race_date - timedelta(days=days)
    note = ""
    if (race_date - date.today()).days > 15:        # window not yet observable/forecastable
        end, start = date.today() - timedelta(days=1), date.today() - timedelta(days=days)
        note = "proxy: last 14 days before today (race too far away)"
    results = []
    for name, fn in (("open-meteo", open_meteo), ("openweather", openweather)):
        if provider not in ("auto", name):
            continue
        if name == "openweather" and provider == "auto" and not config.OPENWEATHER_API_KEY:
            continue                                  # no key: silently use Open-Meteo only
        try:
            s = _summarise(fn(lat, lon, start, end), name)
            s["note"] = note
            results.append(s)
        except Exception as e:                       # missing key / network issue -> skip provider
            print(f"   [weather] {name} unavailable: {e}")
    if not results:
        return {}, []
    best = max(results, key=lambda s: s["richness"])
    return best, results
