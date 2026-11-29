"""Air temperature at the track during a ride, from weather history.

Neither a Garmin watch nor a GoPro records the air temperature (the GoPro only
logs its own internal temperature, which climbs as it heats up). So this looks
up the hourly 2 m air temperature for the ride's day and place from Open-Meteo
(free, no account), and interpolates it to every moment of the ride.

Privacy: only the position rounded to 0.01° (about 1 km) and the date are
sent. Results are cached in a small JSON file, so each day and place is looked
up once; the public demo ships its cache and never looks anything up.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"  # recent days (~3 months)
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"  # older history
TIMEOUT_S = 10


def cache_file() -> Path:
    return Path(
        os.environ.get(
            "GPS_LAP_TIMER_WEATHER_CACHE", PROJECT_ROOT / "weather_cache.json"
        )
    )


def lookups_allowed() -> bool:
    """Off in the public demo and in tests (GPS_LAP_TIMER_WEATHER=off): cache only."""
    return (
        os.environ.get("GPS_LAP_TIMER_WEATHER", "on") != "off"
        and os.environ.get("GPS_LAP_TIMER_DEMO") != "1"
    )


def _key(lat: float, lon: float, day: str) -> str:
    return f"{lat:.2f},{lon:.2f},{day}"


def _read_cache() -> dict:
    try:
        return json.loads(cache_file().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cache(cache: dict) -> None:
    path = cache_file()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    tmp.replace(path)


def _fetch(lat: float, lon: float, day: str) -> dict | None:
    """Hourly temperature (°C, UTC hours) for one day, or None if unavailable."""
    params = {
        "latitude": f"{lat:.2f}",
        "longitude": f"{lon:.2f}",
        "start_date": day,
        "end_date": day,
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    recent = datetime.fromisoformat(day).replace(tzinfo=UTC) > datetime.now(
        UTC
    ) - timedelta(days=80)
    for url in [FORECAST_URL, ARCHIVE_URL] if recent else [ARCHIVE_URL]:
        try:
            r = requests.get(
                url,
                params=params,
                timeout=TIMEOUT_S,
                headers={"User-Agent": "gps-lap-timer"},
            )
        except requests.RequestException:
            continue
        if r.status_code != 200:
            continue
        hourly = (r.json() or {}).get("hourly") or {}
        times, temps = hourly.get("time") or [], hourly.get("temperature_2m") or []
        pairs = [(t, v) for t, v in zip(times, temps, strict=False) if v is not None]
        if pairs:
            return {"time_utc": [t for t, _ in pairs], "temp_c": [v for _, v in pairs]}
    return None


def hourly_temps(lat: float, lon: float, day: str) -> dict | None:
    """Cached hourly temperatures for a place and UTC day (looked up if allowed)."""
    key = _key(lat, lon, day)
    cache = _read_cache()
    if key in cache:
        return cache[key]
    if not lookups_allowed():
        return None
    found = _fetch(round(lat, 2), round(lon, 2), day)
    if found:
        cache[key] = found
        _write_cache(cache)
    return found


SOURCE = "Open-Meteo hourly 2 m air temperature"


def ride_hourly(ride: pd.DataFrame) -> pd.DataFrame:
    """The hourly readings covering a ride (from an hour before to an hour
    after), as time_utc / temp_c. Empty if unknown. This is what gets stored
    with the ride, so the database keeps the source data long term."""
    cols = ["time_utc", "temp_c"]
    if ride.empty:
        return pd.DataFrame(columns=cols)
    lat, lon = float(ride["lat"].median()), float(ride["lon"].median())
    start, end = ride["time"].iloc[0], ride["time"].iloc[-1]
    times, temps = [], []
    first = (start - pd.Timedelta(hours=1)).normalize()
    last = (end + pd.Timedelta(hours=1)).normalize()
    for day in pd.date_range(first, last, freq="D"):
        data = hourly_temps(lat, lon, day.strftime("%Y-%m-%d"))
        if data:
            times += data["time_utc"]
            temps += data["temp_c"]
    if not times:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(times, utc=True),
            "temp_c": np.asarray(temps, float),
        }
    ).sort_values("time_utc")
    window = (out["time_utc"] >= start - pd.Timedelta(hours=1)) & (
        out["time_utc"] <= end + pd.Timedelta(hours=1)
    )
    return out[window].reset_index(drop=True)


def ride_temperature(ride: pd.DataFrame) -> pd.Series | None:
    """Air temperature (°C) at every point of the ride, or None if unknown."""
    hourly = ride_hourly(ride)
    if hourly.empty:
        return None
    start = ride["time"].iloc[0]
    x = (hourly["time_utc"] - start).dt.total_seconds().to_numpy()
    t = (ride["time"] - start).dt.total_seconds().to_numpy()
    return pd.Series(np.interp(t, x, hourly["temp_c"].to_numpy()), index=ride.index)
