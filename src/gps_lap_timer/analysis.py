"""Analyse one ride end to end, without the UI.

The app and the database saver both use this, so a ride saved from "Save all
rides" has exactly the numbers you'd see opening it in the app with the same
lines. Everything is metric (metres, seconds, km/h); units are a display
choice only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gps_lap_timer.body import has_hr, lap_body
from gps_lap_timer.coach import split_times
from gps_lap_timer.corners import MAX_CORNERS, Corner, corner_times, find_corners
from gps_lap_timer.laps import (
    auto_gate,
    clean_laps,
    find_crossings,
    gate_at,
    lap_table,
    section_passes,
)
from gps_lap_timer.starts import find_starts, holeshot_times
from gps_lap_timer.tracks import index_for_line, line_at

MPH = 1.609344
START_TARGETS_KMH = [20 * MPH, 30 * MPH]  # stored as 0-20 and 0-30 mph


@dataclass
class Settings:
    """Where the lines are and how laps are judged (all metric)."""

    gate_idx: int
    width_m: float = 20.0
    min_lap_s: float = 30.0
    tolerance: float = 0.25
    sec_start: int | None = None
    sec_end: int | None = None
    holeshot: int | None = None
    track_name: str | None = None


@dataclass
class RideResult:
    settings: Settings
    laps: pd.DataFrame
    clean: pd.DataFrame
    body: pd.DataFrame
    corners: list[Corner]
    corner_runs: pd.DataFrame
    splits: pd.DataFrame | None
    passes: pd.DataFrame | None
    starts: pd.DataFrame
    lines: dict[str, Any] = field(default_factory=dict)  # saved positions of the lines


def settings_for(
    df: pd.DataFrame, track: dict[str, Any] | None, **overrides: Any
) -> Settings | None:
    """Lines from a saved track if this ride goes through it, else auto-placed."""
    if track:
        idx = index_for_line(df, track["start"])
        if idx is not None:

            def place(key: str) -> int | None:
                line = track.get(key)
                return index_for_line(df, line) if line else None

            return Settings(
                gate_idx=idx,
                width_m=float(track.get("width_m", 20.0)),
                sec_start=place("sec_start"),
                sec_end=place("sec_end"),
                holeshot=place("holeshot"),
                track_name=track["name"],
                **overrides,
            )
    idx = auto_gate(df)
    return Settings(gate_idx=idx, **overrides) if idx is not None else None


def analyse(df: pd.DataFrame, s: Settings, total_kcal: float | None) -> RideResult:
    gate = gate_at(df, s.gate_idx, s.width_m)
    laps = lap_table(df, find_crossings(df, gate, s.min_lap_s), s.tolerance)
    clean = clean_laps(laps)
    body = lap_body(df, laps, total_kcal) if len(laps) else pd.DataFrame()

    corners: list[Corner] = []
    runs = pd.DataFrame()
    splits = None
    if len(clean):
        ref = clean.loc[clean["time_s"].idxmin()]
        corners = find_corners(df, ref)
        if len(corners) > MAX_CORNERS:
            corners = []
        runs = corner_times(df, clean, corners, width_m=s.width_m)
        splits = split_times(df, clean, corners, s.width_m) if corners else None

    passes = None
    if s.sec_start is not None and s.sec_end is not None:
        passes = section_passes(
            df, gate_at(df, s.sec_start, s.width_m), gate_at(df, s.sec_end, s.width_m)
        )

    starts = find_starts(df, START_TARGETS_KMH)
    if s.holeshot is not None and not starts.empty:
        starts = holeshot_times(df, starts, gate_at(df, s.holeshot, s.width_m))

    lines = {"start": line_at(df, s.gate_idx)}
    for key in ("sec_start", "sec_end", "holeshot"):
        idx = getattr(s, key)
        if idx is not None:
            lines[key] = line_at(df, idx)
    return RideResult(
        s, laps, clean, body, corners, runs, splits, passes, starts, lines
    )


def ride_summary(df: pd.DataFrame, r: RideResult) -> dict[str, Any]:
    """One row describing the ride (for the rides table)."""
    clean = r.clean
    ideal = None
    if r.splits is not None:
        best = r.splits.min()
        ideal = None if best.isna().any() else float(best.sum())
    return {
        "start_utc": df["time"].iloc[0].to_pydatetime(),
        "duration_s": float(df["t"].iloc[-1]),
        "distance_m": float(df["dist"].iloc[-1]),
        "calories": df.attrs.get("calories"),
        "avg_hr": float(df["heart_rate"].mean()) if has_hr(df) else None,
        "max_hr": float(df["heart_rate"].max()) if has_hr(df) else None,
        "track_name": r.settings.track_name,
        "line_width_m": r.settings.width_m,
        "laps": len(r.laps),
        "clean_laps": len(clean),
        "best_lap_s": float(clean["time_s"].min()) if len(clean) else None,
        "avg_lap_s": float(clean["time_s"].mean()) if len(clean) else None,
        "lap_spread_s": float(clean["time_s"].std()) if len(clean) > 1 else None,
        "ideal_lap_s": ideal,
        # Which GPS the laps were measured with: "watch", or "gopro+watch" when
        # GoPro 10 Hz data replaced the watch's track where it filmed.
        "gps_source": "gopro+watch"
        if "source" in df and (df["source"] == "gopro").any()
        else "watch",
    }


def none_if_nan(v: Any) -> Any:
    """Postgres wants None, not NaN, for a missing number."""
    if v is None:
        return None
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v
