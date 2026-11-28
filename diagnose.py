"""Checks whether FastF1 can reach the data servers. Run:  python diagnose.py"""
import sys, requests, config

def probe(name, url):
    try:
        r = requests.get(url, timeout=15)
        print(f"  {name:<28} HTTP {r.status_code}")
        return r.status_code < 500
    except Exception as e:
        print(f"  {name:<28} FAILED: {type(e).__name__}: {str(e)[:90]}")
        return False

import fastf1
print("fastf1 version:", fastf1.__version__, "| python", sys.version.split()[0])
print("Network checks:")
probe("F1 livetiming", "https://livetiming.formula1.com/static/")
probe("Jolpica (Ergast mirror)", "https://api.jolpi.ca/ergast/f1/2024/1.json")
probe("OpenF1 (fallback source)", "https://api.openf1.org/v1/sessions?year=2025&session_name=Race")
probe("Open-Meteo archive", "https://archive-api.open-meteo.com/v1/archive?latitude=1&longitude=1&start_date=2024-01-01&end_date=2024-01-02&daily=temperature_2m_max")
fastf1.Cache.enable_cache(str(config.CACHE_DIR))
for yr, rnd in ((2024, 1), (2025, 1)):
    try:
        s = fastf1.get_session(yr, rnd, "R")
        s.load(telemetry=False, messages=False)
        print(f"Session {yr} R{rnd}: OK, {len(s.laps)} laps")
    except Exception as e:
        print(f"Session {yr} R{rnd}: FAILED -> {type(e).__name__}: {e}")
print("\nIf livetiming is 403 but OpenF1 is 200: just run  python main.py --source openf1 .\nIf livetiming FAILED: VPN/firewall/proxy/DNS issue. If sessions fail but network is OK: pip install -U fastf1 and delete the cache/ folder.")
