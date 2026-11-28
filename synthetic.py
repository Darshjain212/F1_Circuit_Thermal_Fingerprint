"""Offline synthetic race data so you can verify the whole pipeline without network access.
Ground truth: degradation grows with track temperature, differs by circuit and compound."""
import numpy as np
import pandas as pd

CIRCUITS = [("Melbourne", -37.85, 144.97, 0.9), ("Suzuka", 34.84, 136.54, 1.2), ("Sakhir", 26.03, 50.51, 1.3),
            ("Silverstone", 52.07, -1.02, 1.1), ("Monza", 45.62, 9.29, 0.8), ("Austin", 30.13, -97.64, 1.0)]
BASE = {"SOFT": 0.09, "MEDIUM": 0.055, "HARD": 0.035}
TEMP_SLOPE = 0.004   # extra s/lap per degC (true b_temp)


def make(years=(2025, 2026), seed=0):
    rng = np.random.default_rng(seed)
    events, laps = [], []
    for yr in years:
        for rnd, (loc, lat, lon, k) in enumerate(CIRCUITS, start=1):
            race_date = pd.Timestamp(f"{yr}-03-01") + pd.Timedelta(days=14 * rnd)
            track = rng.normal(38, 8)
            events.append({"year": yr, "round": rnd, "event": f"{loc} GP", "location": loc,
                           "country": "", "race_date": race_date, "lat": lat, "lon": lon,
                           "prerace_tmean": track - 14 + rng.normal(0, 1.5),
                           "prerace_tmax": track - 9 + rng.normal(0, 1.5),
                           "prerace_tmin": track - 20, "prerace_precip": abs(rng.normal(5, 4)),
                           "weather_provider": "synthetic"})
            total = 57
            for d in range(20):
                drv, pace = f"D{d:02d}", 80 + rng.normal(0, 0.4)
                pit = int(rng.integers(18, 32))
                for stint, (a, b) in enumerate([(2, pit), (pit + 2, total)], start=1):
                    comp = rng.choice(["SOFT", "MEDIUM", "HARD"], p=[.25, .45, .3])
                    for lap in range(a, b + 1):
                        age = lap - a
                        deg = BASE[comp] * k + TEMP_SLOPE * (track - 38)
                        lt = (pace + deg * age + 0.03 * 110 * (total - lap) / (total - 1)
                              + rng.normal(0, 0.15) + (rng.exponential(0.8) if rng.random() < .04 else 0))
                        laps.append({"year": yr, "round": rnd, "event": f"{loc} GP", "location": loc,
                                     "driver": drv, "lap": lap, "lap_time": lt, "stint": stint,
                                     "compound": comp, "tyre_life": age + 1, "track_status": "1",
                                     "pit_in": lap == b and stint == 1, "pit_out": lap == a and stint == 2,
                                     "is_accurate": True, "deleted": False, "rainfall": 0.0,
                                     "air_temp": track - 12 + rng.normal(0, .3), "track_temp": track + rng.normal(0, .5),
                                     "humidity": 50 + rng.normal(0, 3), "wind": 2 + abs(rng.normal(0, .5))})
    ev = pd.DataFrame(events)
    nxt = ev.iloc[[0]].copy()   # pretend "next race" = Melbourne again, in the future
    return ev, pd.DataFrame(laps)
