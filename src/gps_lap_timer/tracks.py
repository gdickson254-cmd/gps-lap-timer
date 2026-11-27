"""Track library: save a track's start/finish line (and section), recognise the
track in other activities, and follow your progress there over time.

Lines are stored by position and direction (lat, lon, heading), not by GPS
point number, so they can be placed on any activity that rides through them.
The library is a small JSON file (tracks.json in the project folder by
default; set GPS_LAP_TIMER_TRACKS to move it).
"""

from __future__ import annotations

import json
import math
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import fitdecode
import numpy as np
import pandas as pd
from gpxpy.gpx import GPXException

from gps_lap_timer.laps import (
    EARTH_RADIUS_M,
    add_metrics,
    clean_laps,
    find_crossings,
    gate_at,
    lap_table,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Errors a damaged or unsupported activity file can raise while loading.
UNREADABLE = (ValueError, OSError, zipfile.BadZipFile, fitdecode.FitError, GPXException)


def tracks_file() -> Path:
    """Where the library lives (read each time, so GPS_LAP_TIMER_TRACKS can change)."""
    return Path(os.environ.get("GPS_LAP_TIMER_TRACKS", PROJECT_ROOT / "tracks.json"))


def line_at(df: pd.DataFrame, idx: int) -> dict[str, float]:
    """Describe the line across the track at point `idx` by position and heading."""
    g = gate_at(df, idx)
    return {
        "lat": float(df["lat"].iloc[idx]),
        "lon": float(df["lon"].iloc[idx]),
        "heading_deg": math.degrees(math.atan2(g.dy, g.dx)),
    }


def index_for_line(
    df: pd.DataFrame,
    line: dict[str, float],
    max_m: float = 30.0,
    max_turn_deg: float = 60.0,
) -> int | None:
    """The point in `df` closest to a saved line, travelling the same way, or None."""
    lat0 = df["lat"].iloc[0]
    lon0 = df["lon"].iloc[0]
    lx = (
        math.radians(line["lon"] - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    )
    ly = math.radians(line["lat"] - lat0) * EARTH_RADIUS_M
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    gap = np.hypot(x - lx, y - ly)
    heading = np.degrees(np.arctan2(np.gradient(y), np.gradient(x)))
    turn = np.abs((heading - line["heading_deg"] + 180) % 360 - 180)
    ok = (gap <= max_m) & (turn <= max_turn_deg)
    if not ok.any():
        return None
    return int(np.flatnonzero(ok)[np.argmin(gap[ok])])


def load_tracks(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or tracks_file()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [t for t in data.get("tracks", []) if "name" in t and "start" in t]


def save_track(track: dict[str, Any], path: Path | None = None) -> None:
    """Add a track, or update the one with the same name."""
    path = path or tracks_file()
    tracks = [t for t in load_tracks(path) if t["name"] != track["name"]]
    tracks.append(track)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"tracks": tracks}, indent=2), encoding="utf-8")
    tmp.replace(path)


def delete_track(name: str, path: Path | None = None) -> None:
    path = path or tracks_file()
    tracks = [t for t in load_tracks(path) if t["name"] != name]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"tracks": tracks}, indent=2), encoding="utf-8")
    tmp.replace(path)


def match_track(
    df: pd.DataFrame, tracks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The first saved track whose start/finish line this activity rides through."""
    for track in tracks:
        if index_for_line(df, track["start"]) is not None:
            return track
    return None


def session_for_track(
    track_df: pd.DataFrame,
    track: dict[str, Any],
    min_lap_s: float = 30.0,
    tolerance: float = 0.25,
) -> dict[str, Any] | None:
    """Lap summary for one activity at a saved track (None if it wasn't ridden there)."""
    df = track_df if "x" in track_df else add_metrics(track_df)
    idx = index_for_line(df, track["start"])
    if idx is None:
        return None
    width = float(track.get("width_m", 20.0))
    laps = lap_table(
        df, find_crossings(df, gate_at(df, idx, width), min_lap_s), tolerance
    )
    clean = clean_laps(laps)
    if clean.empty:
        return None
    return {
        "laps": len(laps),
        "clean": len(clean),
        "best_s": float(clean["time_s"].min()),
        "avg_s": float(clean["time_s"].mean()),
        "spread_s": float(clean["time_s"].std()) if len(clean) > 1 else 0.0,
        "lap_times": [(int(r.lap), float(r.time_s)) for r in clean.itertuples()],
    }


def track_history(
    files: list[Path],
    track: dict[str, Any],
    load: Callable[[Path], pd.DataFrame],
    date_of: Callable[[Path], str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every session at `track` among `files`, and your all-time lap leaderboard there.

    `load` turns a file into an activity DataFrame (the app passes a cached loader).
    """
    sessions, board, skipped = [], [], []
    for path in files:
        try:
            df = load(path)
        except UNREADABLE:
            skipped.append(path.name)  # one bad file mustn't hide the rest
            continue
        s = session_for_track(df, track)
        if s is None:
            continue
        date = date_of(path)
        sessions.append(
            {
                "date": date,
                "file": path.name,
                **{k: v for k, v in s.items() if k != "lap_times"},
            }
        )
        board.extend(
            {"date": date, "file": path.name, "lap": n, "time_s": t}
            for n, t in s["lap_times"]
        )
    hist = pd.DataFrame(sessions)
    if not hist.empty:
        hist = hist.sort_values(["date", "file"]).reset_index(drop=True)
    leaders = pd.DataFrame(board)
    if not leaders.empty:
        leaders = leaders.sort_values("time_s").head(10).reset_index(drop=True)
        leaders.insert(0, "rank", range(1, len(leaders) + 1))
    hist.attrs["skipped"] = skipped  # files that couldn't be read
    return hist, leaders


def track_laps(
    files: list[Path],
    track: dict[str, Any],
    load: Callable[[Path], pd.DataFrame],
    date_of: Callable[[Path], str],
    min_lap_s: float = 30.0,
    tolerance: float = 0.25,
) -> list[dict[str, Any]]:
    """Every clean lap at `track`, across all sessions, ready to compare.

    Each lap is timed from the track's saved start/finish line, so distance into
    the lap means the same spot on the track in every session. Returns one dict
    per lap: file, date, session label ("2026-11-15 #2"), lap number, time,
    whether it was that session's best, plus the activity DataFrame and lap row
    for charting. Oldest session first.
    """
    found = []
    for path in files:
        try:
            df = load(path)
        except UNREADABLE:
            continue
        idx = index_for_line(df, track["start"])
        if idx is None:
            continue
        width = float(track.get("width_m", 20.0))
        laps = lap_table(
            df, find_crossings(df, gate_at(df, idx, width), min_lap_s), tolerance
        )
        clean = clean_laps(laps)
        if not clean.empty:
            found.append((date_of(path), path.name, df, clean))
    found.sort(key=lambda f: (f[0], f[1]))
    out: list[dict[str, Any]] = []
    per_day: dict[str, int] = {}
    for date, file_name, df, clean in found:
        per_day[date] = per_day.get(date, 0) + 1
        label = f"{date} #{per_day[date]}"
        best_index = clean["time_s"].idxmin()  # first of any tie
        for row in clean.itertuples():
            out.append(
                {
                    "file": file_name,
                    "date": date,
                    "session": label,
                    "lap": int(row.lap),
                    "time_s": float(row.time_s),
                    "session_best": row.Index == best_index,
                    "df": df,
                    "row": clean.loc[row.Index],
                }
            )
    return out
