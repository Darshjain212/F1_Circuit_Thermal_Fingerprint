"""Central configuration for the Circuit Thermal Fingerprint pipeline."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache"          # FastF1 + weather API cache
DATA_DIR = BASE_DIR / "data"            # raw/clean csv files
OUT_DIR = BASE_DIR / "outputs"          # results, models, dashboard
for _d in (CACHE_DIR, DATA_DIR, OUT_DIR, CACHE_DIR / "weather"):
    _d.mkdir(parents=True, exist_ok=True)

# ---- Season ---------------------------------------------------------------
DEFAULT_YEARS = [2026]                  # current-season calendar; add 2025 etc. via --years

# ---- Physics / cleaning assumptions ---------------------------------------
FUEL_START_KG = 110.0                   # assumed start load, linear burn to 0 (as in the paper)
GAMMA_FIXED = 0.03                      # s per kg, used for the quick OLS slopes (SSM estimates its own)
MIN_STINT_LAPS = 8                      # drop stints shorter than this after cleaning
OUTLIER_FACTOR = 1.07                   # drop laps slower than 107% of the stint median
DRY_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
COMPOUND_IDX = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}

# ---- Weather ---------------------------------------------------------------
PRE_RACE_DAYS = 14                      # window ending the day before the race
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")  # optional (One Call 3.0 day_summary)

# ---- SSM sampler -----------------------------------------------------------
SSM_DRAWS = 500
SSM_TUNE = 500
SSM_CHAINS = 2
SSM_OBS_DIST = "studentt"               # "normal" | "studentt" | "skewnormal"
SSM_MIN_STINTS = 6                      # skip circuits with fewer usable stints

# ---- Approximate circuit coordinates (lat, lon) ----------------------------
# Keyed by lower-case fragments of FastF1's "Location"/"Country". Anything not
# found is geocoded through the free Open-Meteo geocoding API as a fallback.
CIRCUIT_COORDS = {
    "melbourne": (-37.85, 144.97), "shanghai": (31.34, 121.22), "suzuka": (34.84, 136.54),
    "sakhir": (26.03, 50.51), "bahrain": (26.03, 50.51), "jeddah": (21.63, 39.10),
    "miami": (25.96, -80.24), "imola": (44.34, 11.72), "monaco": (43.73, 7.42),
    "monte": (43.73, 7.42), "montr": (45.50, -73.52), "barcelona": (41.57, 2.26),
    "spielberg": (47.22, 14.76), "silverstone": (52.07, -1.02), "spa": (50.44, 5.97),
    "budapest": (47.58, 19.25), "zandvoort": (52.39, 4.54), "monza": (45.62, 9.29),
    "madrid": (40.46, -3.61), "baku": (40.37, 49.85), "singapore": (1.29, 103.86),
    "marina bay": (1.29, 103.86), "austin": (30.13, -97.64), "mexico": (19.40, -99.09),
    "s\u00e3o paulo": (-23.70, -46.70), "sao paulo": (-23.70, -46.70), "las vegas": (36.11, -115.17),
    "lusail": (25.49, 51.45), "qatar": (25.49, 51.45), "yas": (24.47, 54.60), "abu dhabi": (24.47, 54.60),
}
