"""Elevation and hill crests, from the watch's altitude trace.

Why not jumps: a jump face is a couple of metres of rise over ~10 m, crossed in
under a second. The watch's barometric altitude is recorded once a second and
smoothed over several, so jumps simply don't show in it (checked on real
motocross sessions: only the track's broad hills, 3-4 m over 100+ m, appear).
Airtime needs a motion sensor sampling many times a second.

What the altitude *does* show is where the track tops out. Crests that appear
in the same place on most laps are reported, with your speed over the top on
each lap. Barometric altitude lags a little, so positions are approximate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gps_lap_timer.laps import lap_points


@dataclass(frozen=True)
class Crest:
    number: int
    idx: int  # row in the activity DataFrame
    lat: float
    lon: float
    x: float
    y: float
    height_m: float  # rise and fall around the top (the smaller of the two)
    lap_dist_m: float  # where it is on the reference lap


def has_altitude(df: pd.DataFrame) -> bool:
    return "alt_m" in df and df["alt_m"].notna().mean() > 0.5


def _profile(pts: pd.DataFrame, step: float) -> tuple[np.ndarray, np.ndarray]:
    d_pts = np.maximum.accumulate(pts["lap_dist"].to_numpy())
    d = np.arange(0.0, d_pts[-1], step)
    alt = np.interp(
        d, d_pts, pts["alt_m"].interpolate(limit_direction="both").to_numpy()
    )
    alt = pd.Series(alt).rolling(3, center=True, min_periods=1).mean().to_numpy()
    return d, alt


def find_crests(
    df: pd.DataFrame,
    ref_lap: pd.Series,
    min_height_m: float = 1.5,
    window_m: float = 75.0,
    step_m: float = 5.0,
) -> list[Crest]:
    """Hilltops on the reference lap: `min_height_m` up and down within `window_m`."""
    if not has_altitude(df):
        return []
    pts = lap_points(df, ref_lap)
    if len(pts) < 5:
        return []
    d, alt = _profile(pts, step_m)
    w = max(1, int(window_m / step_m))
    d_pts = np.maximum.accumulate(pts["lap_dist"].to_numpy())
    crests: list[Crest] = []
    last_at = -np.inf
    for i in range(w, len(d) - w):
        seg = alt[i - w : i + w + 1]
        if alt[i] < seg.max() or d[i] - last_at < window_m:
            continue
        rise = alt[i] - alt[i - w : i + 1].min()
        fall = alt[i] - alt[i : i + w + 1].min()
        height = min(rise, fall)
        if height < min_height_m:
            continue
        k = int(np.clip(np.searchsorted(d_pts, d[i]), 0, len(pts) - 1))
        row = pts.iloc[k]
        crests.append(
            Crest(
                number=len(crests) + 1,
                idx=int(pts.index[k]),
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                x=float(row["x"]),
                y=float(row["y"]),
                height_m=float(height),
                lap_dist_m=float(d[i]),
            )
        )
        last_at = d[i]
    return crests


def crest_laps(
    df: pd.DataFrame,
    laps: pd.DataFrame,
    crests: list[Crest],
    near_m: float = 20.0,
    window_m: float = 75.0,
) -> pd.DataFrame:
    """For every lap and crest: did the hilltop show up there, and how fast were you?"""
    rows = []
    for lap in laps.itertuples():
        pts = lap_points(df, pd.Series({"start_s": lap.start_s, "end_s": lap.end_s}))
        if len(pts) < 5 or "alt_m" not in pts:
            continue
        d_pts = pts["lap_dist"].to_numpy()
        alt = pts["alt_m"].interpolate(limit_direction="both").to_numpy()
        for c in crests:
            gap = np.hypot(pts["x"].to_numpy() - c.x, pts["y"].to_numpy() - c.y)
            k = int(np.argmin(gap))
            if gap[k] > near_m:
                continue
            around = np.abs(d_pts - d_pts[k]) <= window_m / 2
            top = alt[around].max()
            before = alt[(d_pts >= d_pts[k] - window_m) & (d_pts <= d_pts[k])].min()
            after = alt[(d_pts >= d_pts[k]) & (d_pts <= d_pts[k] + window_m)].min()
            rows.append(
                {
                    "lap": lap.lap,
                    "crest": c.number,
                    "seen": bool(min(top - before, top - after) >= 0.6 * c.height_m),
                    "speed_kmh": float(pts["speed_kmh"].iloc[k]),
                }
            )
    return pd.DataFrame(rows, columns=["lap", "crest", "seen", "speed_kmh"])


def consistent_crests(
    crests: list[Crest], per_lap: pd.DataFrame, min_share: float = 0.6
) -> list[Crest]:
    """Crests that showed up on at least `min_share` of the laps that went past them."""
    if per_lap.empty:
        return []
    share = per_lap.groupby("crest")["seen"].mean()
    return [c for c in crests if share.get(c.number, 0.0) >= min_share]


def align_offset(prof: pd.DataFrame, ref: pd.DataFrame, step_m: float = 5.0) -> float:
    """How far `prof` sits above `ref` (metres), compared at the same distance into the lap.

    The median of the difference, so one hump that differs doesn't skew it.
    Subtract it to remove barometer drift between laps.
    """
    end = min(prof["lap_dist"].max(), ref["lap_dist"].max())
    if not end > step_m:
        return 0.0
    grid = np.arange(0.0, end, step_m)

    def at(p: pd.DataFrame) -> np.ndarray:
        d = np.maximum.accumulate(p["lap_dist"].to_numpy())
        a = p["alt_m"].interpolate(limit_direction="both").to_numpy()
        return np.interp(grid, d, a)

    return float(np.median(at(prof) - at(ref)))


def _on_grid(p: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    d = np.maximum.accumulate(p["lap_dist"].to_numpy())
    a = p["alt_m"].interpolate(limit_direction="both").to_numpy()
    out = np.interp(grid, d, a)
    out[grid > d[-1]] = np.nan
    return out


def drift_correction(prof: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Per-point correction (metres) that removes barometer drift from `prof`.

    Drift keeps going *during* a lap, not just between laps, so this fits the
    difference from the reference lap as a straight line along the lap
    (offset + gradual slope) and returns that line at `prof`'s points.
    Subtract it from prof's altitude.
    """
    end = min(prof["lap_dist"].max(), ref["lap_dist"].max())
    if not end > 10:
        return np.zeros(len(prof))
    grid = np.arange(0.0, end, 5.0)
    diff = _on_grid(prof, grid) - _on_grid(ref, grid)
    ok = ~np.isnan(diff)
    if ok.sum() < 3:
        return np.zeros(len(prof))
    slope, offset = np.polyfit(grid[ok], diff[ok], 1)
    return offset + slope * prof["lap_dist"].to_numpy()


def track_profile(
    df: pd.DataFrame, laps: pd.DataFrame, ref_lap: pd.Series, step_m: float = 5.0
) -> pd.DataFrame:
    """The track's elevation shape: every lap drift-corrected to the reference,
    then the median at each point. Averaging laps cancels most barometer noise."""
    ref = elevation_profile(df, ref_lap)
    grid = np.arange(0.0, ref["lap_dist"].max(), step_m)
    stack = []
    for lap in laps.itertuples():
        prof = elevation_profile(
            df, pd.Series({"start_s": lap.start_s, "end_s": lap.end_s})
        )
        if len(prof) < 5:
            continue
        fixed = prof.assign(alt_m=prof["alt_m"] - drift_correction(prof, ref))
        stack.append(_on_grid(fixed, grid))
    if not stack:
        return pd.DataFrame(columns=["lap_dist", "alt_m", "laps"])
    arr = np.vstack(stack)
    with np.errstate(all="ignore"):
        med = np.nanmedian(arr, axis=0)
    return pd.DataFrame(
        {"lap_dist": grid, "alt_m": med, "laps": np.sum(~np.isnan(arr), axis=0)}
    )


def elevation_profile(df: pd.DataFrame, lap: pd.Series) -> pd.DataFrame:
    """Distance into the lap vs altitude (for charting)."""
    pts = lap_points(df, lap)
    return pd.DataFrame({"lap_dist": pts["lap_dist"], "alt_m": pts["alt_m"]})
