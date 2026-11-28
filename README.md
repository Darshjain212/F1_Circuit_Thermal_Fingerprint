# F1 Circuit Thermal Fingerprint

Estimates **tyre degradation per circuit and compound** and how it responds to temperature, using:

1. **Bayesian state-space model** (PyMC) per circuit, adapted from Cappello & Hoegh (2025):
   latent tyre pace, pit stops as resets, fuel effect, robust (Student-t / skew-normal) lap errors,
   plus a **temperature term** `b_temp` (extra s/lap of degradation per +1 C track temperature).
2. **Gradient boosting** (scikit-learn) predicting stint degradation rate from weather, compound and
   circuit features, with 10-90% quantile bands, validated with race-grouped cross-validation.
3. **Pre-race weather (14 days before race day)** from Open-Meteo (free) and OpenWeather (optional key).
   Each race scores both providers on richness (coverage x variables) and uses the richer one;
   the comparison is saved to `outputs/weather_provider_comparison.csv`.
4. **Next-race forecast**: finds the next race on the FastF1 calendar and predicts degradation per
   compound from the pre-race weather window.
5. **Plotly dashboard** at `outputs/dashboard.html`.

## Setup (Python 3.10 - 3.12)

```bash
cd f1_circuit_fingerprint
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
# 1. Sanity check, offline, synthetic data (about 5-10 minutes with the SSM; add --skip-ssm for seconds)
python main.py --demo

# 2. Real data, current season calendar (completed races only)
python main.py

# 3. Recommended: add history so temperature effects are identifiable
python main.py --years 2024 2025 2026

# Useful flags
python main.py --years 2026 --max-races 3          # quick test
python main.py --skip-ssm                          # ML + dashboard only (fast)
python main.py --obs-dist skewnormal               # alternative observation noise
python main.py --weather open-meteo                # force one provider
```

Optional OpenWeather (One Call 3.0 needs a key with the "One Call by Call" plan enabled):

```bash
export OPENWEATHER_API_KEY=your_key      # Windows PowerShell: $env:OPENWEATHER_API_KEY="your_key"
```

First real run downloads FastF1 data (a few minutes per season) and caches it in `cache/` and `data/`,
so reruns are fast.

## Data sources

`--source auto` (default) tries FastF1 first and switches to **OpenF1** (free, no key) if F1's live-timing
server refuses the connection (HTTP 403, common on VPNs, cloud notebooks and some networks).
Force one with `--source openf1` or `--source fastf1`. Run `python diagnose.py` to see what your network allows.

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `circuit_fingerprint_ssm.csv` | per-circuit degradation rate per compound (95% CI), `b_temp`, R-hat |
| `stint_table.csv` | one row per stint with slope, weather and pre-race features |
| `next_race_forecast.csv` | predicted s/lap per compound for the next race, with 10-90% band |
| `feature_importance.csv` | permutation importance of the GBM |
| `weather_provider_comparison.csv` | both providers' pre-race summaries and which was chosen |
| `dashboard.html` | interactive dashboard (open in a browser) |

## Notes and honest limitations

* Check `rhat_max` in the SSM output: values above about 1.01 mean increase `--draws` in `config.py`.
* `b_temp` is only identifiable when a circuit has races at different temperatures, so use several seasons.
* Fuel is assumed to burn linearly from 110 kg; change `FUEL_START_KG` in `config.py` if regulations differ.
* Circuit coordinates are approximate (city-level) and unknown circuits are geocoded automatically.
* Track evolution (rubbering in) is not modelled separately and slightly confounds early-stint pace.
* To add circuit geometry, create `data/circuit_attributes.csv` with a `location` column (matching
  FastF1 location names) and numeric columns such as `tyre_stress` or `track_length_km`; they are
  picked up automatically as GBM features.
* Not yet tested against the live FastF1 servers (my sandbox cannot reach them); the demo mode
  verifies the full pipeline on synthetic data.
