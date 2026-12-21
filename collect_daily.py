"""
Build up a longer real ERCOT sample one day at a time.

ERCOT's public real-time price report only keeps about a week, so the
real-data models in this repo only had 166 hours to work with. This script
pulls the last week of each report and saves every complete operating day it
doesn't have yet to data/collected/<report>/<YYYY-MM-DD>.csv.gz. Running it
once a day keeps the sample growing.

    python collect_daily.py            # save new days
    python collect_daily.py --commit   # save, then git commit and push them

A day is only saved once it is at least two days old, so the late wind and
solar actuals have had time to publish.
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import gridstatus
from gridstatus import Markets

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "collected")
TZ = ZoneInfo("US/Central")
LOOKBACK_DAYS = 7
SETTLE_DAYS = 2

iso = gridstatus.Ercot()

REPORTS = {
    "rtm_spp": lambda s, e: iso.get_spp(date=s, end=e, market=Markets.REAL_TIME_15_MIN,
                                        location_type="Trading Hub"),
    "dam_spp": lambda s, e: iso.get_spp(date=s, end=e, market=Markets.DAY_AHEAD_HOURLY,
                                        location_type="Trading Hub"),
    "wind_actual_forecast": lambda s, e: iso.get_wind_actual_and_forecast_hourly(date=s, end=e),
    "solar_actual_forecast": lambda s, e: iso.get_solar_actual_and_forecast_hourly(date=s, end=e),
    "load_weather_zone": lambda s, e: iso.get_load_by_weather_zone(date=s, end=e),
}


def collect():
    today = datetime.now(TZ).date()
    start = today - timedelta(days=LOOKBACK_DAYS)
    last_complete = today - timedelta(days=SETTLE_DAYS)
    saved = []
    failures = 0

    for name, pull in REPORTS.items():
        folder = os.path.join(OUT, name)
        os.makedirs(folder, exist_ok=True)
        try:
            df = pull(start.isoformat(), today.isoformat())
        except Exception as e:
            print(f"{name}: pull failed ({type(e).__name__}: {e})")
            failures += 1
            continue

        day = df["Interval Start"].dt.tz_convert(TZ).dt.date
        for d in sorted(set(day)):
            if d > last_complete:
                continue
            path = os.path.join(folder, f"{d.isoformat()}.csv.gz")
            if os.path.exists(path):
                continue
            df[day == d].to_csv(path, index=False)
            saved.append(path)
            print(f"{name}: saved {d} ({(day == d).sum()} rows)")

    if failures == len(REPORTS):
        sys.exit("Every pull failed. ERCOT may be blocking this IP.")
    return saved


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def commit(saved):
    if not saved:
        print("Nothing new to commit.")
        return
    days = sorted({os.path.basename(p)[:10] for p in saved})
    label = days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"
    git("pull", "--rebase", "--quiet")
    git("add", "data/collected")
    r = git("commit", "-m", f"Add ERCOT data for {label}")
    print(r.stdout or r.stderr)
    r = git("push", "--quiet")
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--commit", action="store_true", help="git commit and push new days")
    args = p.parse_args()
    saved = collect()
    if args.commit:
        commit(saved)
