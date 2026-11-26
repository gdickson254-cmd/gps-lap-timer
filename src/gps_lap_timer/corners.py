"""Corner analysis: find the corners on a reference lap, then time every lap through each.

A corner is a stretch of the reference lap where the track bends sharply in one
direction (found from its shape, since on a flowing track speed barely dips).
Each corner gets an entry line just before the bend and an exit line just after
it, and is timed like a mini section with interpolated crossings, recording
entry, minimum and exit speed.

Garmin watches log once a second, so treat apex speeds as approximate; corner
times are interpolated between points and are good to a few tenths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gps_lap_timer.laps import find_crossings, gate_at, lap_points

MAX_CORNERS = 30  # more than this and it's not a lap of a track (e.g. a wandering walk)


@dataclass(frozen=True)
class Corner:
    number: int
    apex_idx: int  # row index into the activity DataFrame
    entry_idx: int
    exit_idx: int
    turn_deg: float  # signed: + = left, - = right
    lat: float
    lon: float

    @property
    def label(self) -> str:
        side = "L" if self.turn_deg > 0 else "R"
        return f"{side} {abs(self.turn_deg):.0f}°"


def find_corners(
    df: pd.DataFrame,
    ref_lap: pd.Series,
    min_bend_deg_per_m: float = 1.0,
    min_turn_deg: float = 30.0,
    step_m: float = 5.0,
) -> list[Corner]:
    """Find corners on `ref_lap` (a row of the lap table) from the track's shape.

    A corner is a run of points where the track bends at least
    `min_bend_deg_per_m` in the same direction, turning `min_turn_deg` or more
    in total. Shape, not speed, defines it: on a flowing track you may barely
    slow down, and your slowest point is often on the exit.
    """
    pts = lap_points(df, ref_lap)
    if len(pts) < 5 or pts["lap_dist"].iloc[-1] < 4 * step_m:
        return []
    # Resample every `step_m` metres along the lap so the bend measure doesn't
    # depend on speed: at walking pace 1 Hz points are ~1.5 m apart and GPS
    # wobble would otherwise look like constant sharp bends.
    d_pts = pts["lap_dist"].to_numpy()
    d_pts = np.maximum.accumulate(d_pts)
    d = np.arange(0.0, d_pts[-1], step_m)
    # Light smoothing (3 samples, ~15 m) to calm GPS wobble without hiding hairpins.
    x = pd.Series(np.interp(d, d_pts, pts["x"].to_numpy()))
    y = pd.Series(np.interp(d, d_pts, pts["y"].to_numpy()))
    x = x.rolling(3, center=True, min_periods=1).mean().to_numpy()
    y = y.rolling(3, center=True, min_periods=1).mean().to_numpy()
    heading = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    turn = np.degrees(np.diff(heading, prepend=heading[0]))  # degrees per sample
    bend = turn / step_m  # degrees per metre, signed (+ left)
    # Each resampled point maps back to the nearest real GPS point.
    nearest = np.clip(np.searchsorted(d_pts, d), 0, len(pts) - 1)
    idx = pts.index.to_numpy()[nearest]
    lat = pts["lat"].to_numpy()[nearest]
    lon = pts["lon"].to_numpy()[nearest]

    sign = np.where(np.abs(bend) >= min_bend_deg_per_m, np.sign(bend), 0)
    # Bridge a single below-threshold point inside a corner (1 Hz sampling).
    for i in range(1, len(sign) - 1):
        if sign[i] == 0 and sign[i - 1] != 0 and sign[i - 1] == sign[i + 1]:
            sign[i] = sign[i - 1]

    corners: list[Corner] = []
    i = 0
    while i < len(sign):
        if sign[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < len(sign) and sign[j + 1] == sign[i]:
            j += 1
        total = float(turn[i : j + 1].sum())
        # Entry/exit lines a little outside the bend.
        pad = max(1, round(10 / step_m))
        # A bend the start/finish line cuts in two can't be timed as one corner.
        cut_by_line = i - pad < 0 or j + pad > len(sign) - 1
        if abs(total) >= min_turn_deg and not cut_by_line:
            apex = i + int(np.argmax(np.abs(bend[i : j + 1])))
            corners.append(
                Corner(
                    number=len(corners) + 1,
                    apex_idx=int(idx[apex]),
                    entry_idx=int(idx[max(i - pad, 0)]),
                    exit_idx=int(idx[min(j + pad, len(idx) - 1)]),
                    turn_deg=total,
                    lat=float(lat[apex]),
                    lon=float(lon[apex]),
                )
            )
        i = j + 1
    return corners


def corner_times(
    df: pd.DataFrame,
    laps: pd.DataFrame,
    corners: list[Corner],
    width_m: float = 20.0,
    max_corner_s: float = 30.0,
) -> pd.DataFrame:
    """Time every lap through every corner.

    Returns one row per (lap, corner) with time_s, entry_kmh, min_kmh and
    exit_kmh. A lap that never crossed a corner's entry and exit lines (it
    went another way, or the GPS missed) has no row for that corner.
    """
    t = df["t"].to_numpy()
    speed = df["speed_kmh"].to_numpy()
    rows = []
    for c in corners:
        entries = np.array(find_crossings(df, gate_at(df, c.entry_idx, width_m), 2.0))
        exits = np.array(find_crossings(df, gate_at(df, c.exit_idx, width_m), 2.0))
        for lap in laps.itertuples():
            # A corner just before the line can start a little before the lap does.
            e_in = entries[(entries >= lap.start_s - 10) & (entries < lap.end_s)]
            if not e_in.size:
                continue
            e = float(e_in[0])
            x_in = exits[(exits > e) & (exits <= e + max_corner_s)]
            if not x_in.size:
                continue
            x = float(x_in[0])
            between = (t > e) & (t < x)
            at_e = float(np.interp(e, t, speed))
            at_x = float(np.interp(x, t, speed))
            rows.append(
                {
                    "lap": lap.lap,
                    "corner": c.number,
                    "entry_t": e,
                    "exit_t": x,
                    "time_s": x - e,
                    "entry_kmh": at_e,
                    "min_kmh": float(min(at_e, at_x, *speed[between])),
                    "exit_kmh": at_x,
                }
            )
    cols = [
        "lap",
        "corner",
        "entry_t",
        "exit_t",
        "time_s",
        "entry_kmh",
        "min_kmh",
        "exit_kmh",
    ]
    return pd.DataFrame(rows, columns=cols)


def corner_summary(times: pd.DataFrame) -> pd.DataFrame:
    """Per corner: best time (and which lap), average, spread and apex speeds."""
    if times.empty:
        return pd.DataFrame()
    g = times.groupby("corner")
    best_row = times.loc[g["time_s"].idxmin()].set_index("corner")
    out = pd.DataFrame(
        {
            "best_s": g["time_s"].min(),
            "best_lap": best_row["lap"],
            "avg_s": g["time_s"].mean(),
            "spread_s": g["time_s"].std().fillna(0.0),
            "best_min_kmh": g["min_kmh"].max(),
            "avg_min_kmh": g["min_kmh"].mean(),
            "laps": g["time_s"].size(),
        }
    )
    # Time left on the table: how much slower than your own best you are on average.
    out["avg_loss_s"] = out["avg_s"] - out["best_s"]
    return out.reset_index()


def lap_vs_lap(times: pd.DataFrame, lap: int, ref_lap: int) -> pd.DataFrame:
    """Time gained (-) or lost (+) in each corner by `lap` against `ref_lap`."""
    a = times[times["lap"] == lap].set_index("corner")["time_s"]
    b = times[times["lap"] == ref_lap].set_index("corner")["time_s"]
    both = a.index.intersection(b.index)
    return pd.DataFrame({"corner": both, "delta_s": (a[both] - b[both]).to_numpy()})
