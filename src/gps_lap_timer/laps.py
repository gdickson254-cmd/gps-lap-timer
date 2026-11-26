"""Lap detection: find every time the track crosses a start/finish gate.

The track is projected to a flat local x/y grid in metres (accurate enough for
a course a few kilometres across). A gate is a short line segment placed across
the track. A lap ends each time the track crosses the gate in the same direction
as the gate was set, with the crossing time interpolated between GPS points.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0


def add_metrics(track: pd.DataFrame) -> pd.DataFrame:
    """Add local x/y (m), elapsed seconds, cumulative distance (m) and speed (km/h)."""
    df = track.copy()
    lat0 = math.radians(df["lat"].iloc[0])
    lon0 = df["lon"].iloc[0]
    df["x"] = np.radians(df["lon"] - lon0) * EARTH_RADIUS_M * math.cos(lat0)
    df["y"] = np.radians(df["lat"] - df["lat"].iloc[0]) * EARTH_RADIUS_M
    df["t"] = (df["time"] - df["time"].iloc[0]).dt.total_seconds()
    step = np.hypot(df["x"].diff(), df["y"].diff()).fillna(0.0)
    df["dist"] = step.cumsum()
    dt = df["t"].diff()
    raw_pos = (step / dt).where(dt > 0).fillna(0.0) * 3.6
    # Smooth over ~5 points: 1 Hz GPS positions are noisy point to point.
    pos_kmh = raw_pos.rolling(5, center=True, min_periods=1).median()
    if "device_speed_ms" in df and df["device_speed_ms"].notna().mean() > 0.9:
        # The watch's own speed reading: far less noisy than position deltas...
        dev = df["device_speed_ms"].interpolate(limit_direction="both") * 3.6
        # ...but it occasionally sticks or drops out for a few seconds (seen on
        # real data: 8.6 mph for 4 s while the positions moved at ~31 mph).
        # Where it disagrees badly with the positions, trust the positions.
        bad = (dev - pos_kmh).abs() > np.maximum(10.0, 0.35 * pos_kmh)
        df["speed_glitch"] = bad
        fixed = dev.where(~bad, pos_kmh)
        df["speed_kmh"] = fixed.rolling(3, center=True, min_periods=1).median()
    else:
        df["speed_kmh"] = pos_kmh
    # Acceleration (+) / braking (-) in g, from the change in speed, lightly smoothed.
    speed_ms = df["speed_kmh"].to_numpy() / 3.6
    accel = np.gradient(speed_ms, df["t"].to_numpy()) / 9.81
    df["accel_g"] = (
        pd.Series(np.nan_to_num(accel, nan=0.0, posinf=0.0, neginf=0.0), index=df.index)
        .rolling(3, center=True, min_periods=1)
        .mean()
    )
    return df


@dataclass(frozen=True)
class Gate:
    """A start/finish line: a segment from (x1, y1) to (x2, y2) in local metres.

    (dx, dy) is the direction of travel the gate counts crossings for.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    dx: float
    dy: float


def gate_at(df: pd.DataFrame, index: int, width_m: float = 20.0) -> Gate:
    """Place a gate across the track at point `index`, perpendicular to travel."""
    n = len(df)
    index = max(0, min(index, n - 1))
    # Direction of travel from points a few metres either side of `index`.
    lo, hi = max(0, index - 2), min(n - 1, index + 2)
    if hi == lo:
        raise ValueError("Track is too short to place a gate.")
    dx = df["x"].iloc[hi] - df["x"].iloc[lo]
    dy = df["y"].iloc[hi] - df["y"].iloc[lo]
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    cx, cy = df["x"].iloc[index], df["y"].iloc[index]
    half = width_m / 2
    # Perpendicular to (dx, dy) is (-dy, dx).
    return Gate(cx - dy * half, cy + dx * half, cx + dy * half, cy - dx * half, dx, dy)


def gate_latlon(df: pd.DataFrame, gate: Gate) -> list[tuple[float, float]]:
    """Convert a gate's end points back to (lat, lon) for drawing on a map."""
    lat0 = df["lat"].iloc[0]
    lon0 = df["lon"].iloc[0]
    cos0 = math.cos(math.radians(lat0))

    def back(x: float, y: float) -> tuple[float, float]:
        lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
        lon = lon0 + math.degrees(x / (EARTH_RADIUS_M * cos0))
        return lat, lon

    return [back(gate.x1, gate.y1), back(gate.x2, gate.y2)]


def find_crossings(
    df: pd.DataFrame, gate: Gate, min_lap_s: float = 10.0, min_away_m: float = 25.0
) -> list[float]:
    """Return interpolated track times (seconds) at which the gate is crossed.

    Only crossings in the gate's direction count. A crossing is ignored unless
    at least `min_lap_s` seconds have passed since the last one *and* the track
    went at least `min_away_m` metres from the line in between. GPS wobble
    while standing or parked near the line never gets that far, so it can't
    create phantom laps however long the stop.
    """
    x = df["x"].to_numpy()
    y = df["y"].to_numpy()
    t = df["t"].to_numpy()
    away = np.hypot(x - (gate.x1 + gate.x2) / 2, y - (gate.y1 + gate.y2) / 2)
    gx, gy = gate.x2 - gate.x1, gate.y2 - gate.y1
    # Every track step i -> i+1, tested against the gate segment at once.
    px, py = x[:-1], y[:-1]
    sx, sy = np.diff(x), np.diff(y)
    denom = sx * gy - sy * gx
    qpx, qpy = gate.x1 - px, gate.y1 - py
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (qpx * gy - qpy * gx) / denom  # position along the track step
        v = (qpx * sy - qpy * sx) / denom  # position along the gate
    forward = sx * gate.dx + sy * gate.dy > 0  # not the wrong way, not stopped
    hit = forward & (denom != 0) & (u >= 0) & (u < 1) & (v >= 0) & (v <= 1)
    crossings: list[float] = []
    last_i = 0
    for i in np.flatnonzero(hit):
        when = float(t[i] + u[i] * (t[i + 1] - t[i]))
        if not crossings or (
            when - crossings[-1] >= min_lap_s
            and away[last_i : i + 1].max() >= min_away_m
        ):
            crossings.append(when)
            last_i = i + 1
    return crossings


def lap_table(
    df: pd.DataFrame, crossings: list[float], tolerance: float = 0.25
) -> pd.DataFrame:
    """One row per complete lap between consecutive gate crossings.

    Each lap gets a `status`: "clean" if its time and distance are both within
    `tolerance` (e.g. 25%) of the median lap; "slow" if it took longer (a pit
    stop, a crash or a missed crossing); or "short" if it was quicker or shorter
    in distance (a cut-through or GPS glitch). `gap_to_best_s` is measured from
    the best clean lap.
    """
    laps = _spans(df, list(itertools.pairwise(crossings)), "lap")
    laps["status"] = pd.Series(dtype="object")
    laps["gap_to_best_s"] = pd.Series(dtype="float64")
    if not laps.empty:
        median_t = laps["time_s"].median()
        median_d = laps["distance_m"].median()
        laps["status"] = np.select(
            [
                laps["time_s"] > median_t * (1 + tolerance),
                (laps["time_s"] < median_t * (1 - tolerance))
                | (laps["distance_m"] < median_d * (1 - tolerance)),
            ],
            ["slow", "short"],
            default="clean",
        )
        clean = laps.loc[laps["status"] == "clean", "time_s"]
        best = clean.min() if not clean.empty else laps["time_s"].min()
        laps["gap_to_best_s"] = laps["time_s"] - best
    return laps


def _spans(
    df: pd.DataFrame, spans: list[tuple[float, float]], label: str
) -> pd.DataFrame:
    """Time, distance and speed for each (start_s, end_s) span of the track."""
    t = df["t"].to_numpy()
    dist = df["dist"].to_numpy()
    speed = df["speed_kmh"].to_numpy()
    rows = []
    for n, (start, end) in enumerate(spans, start=1):
        inside = (t >= start) & (t <= end)
        duration = end - start
        distance = float(np.interp(end, t, dist) - np.interp(start, t, dist))
        rows.append(
            {
                label: n,
                "start_s": start,
                "end_s": end,
                "time_s": duration,
                "distance_m": distance,
                "avg_kmh": distance / duration * 3.6 if duration > 0 else 0.0,
                "max_kmh": float(speed[inside].max()) if inside.any() else 0.0,
            }
        )
    cols = [label, "start_s", "end_s", "time_s", "distance_m", "avg_kmh", "max_kmh"]
    return pd.DataFrame(rows, columns=cols)


def section_passes(
    df: pd.DataFrame,
    start_gate: Gate,
    end_gate: Gate,
    min_s: float = 5.0,
) -> pd.DataFrame:
    """Time every pass through a section, from crossing `start_gate` to `end_gate`.

    For a stretch of track you ride through but never lap on its own (a second
    track joined to the main one, a hill, a rhythm section). Each end crossing
    is paired with the most recent start crossing before it; a start with no
    end (you turned off part-way) is dropped. Passes quicker than `min_s` are
    ignored as GPS glitches.
    """
    starts = find_crossings(df, start_gate, min_lap_s=min_s)
    ends = find_crossings(df, end_gate, min_lap_s=min_s)
    spans: list[tuple[float, float]] = []
    last_end = -np.inf
    for e in ends:
        opened = [s for s in starts if last_end < s < e - min_s]
        if opened:
            spans.append((opened[-1], e))
            last_end = e
    passes = _spans(df, spans, "pass")
    passes["gap_to_best_s"] = (
        passes["time_s"] - passes["time_s"].min()
        if len(passes)
        else pd.Series(dtype=float)
    )
    return passes


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    return laps[laps["status"] == "clean"] if not laps.empty else laps


def auto_gate(
    df: pd.DataFrame,
    width_m: float = 20.0,
    min_lap_s: float = 30.0,
    tolerance: float = 0.25,
    candidates: int = 80,
) -> int | None:
    """Pick the track point where a start/finish line gives the best laps.

    Tries lines at points spread along the track (skipping places where you were
    stopped or crawling, like the pits) and keeps the one producing the most
    clean laps, breaking ties by the most consistent lap times. Returns None
    when no spot gives at least two clean laps.
    """
    speed = df["speed_kmh"].to_numpy()
    moving = speed > 1.0
    if not moving.any():
        return None
    fast_enough = np.flatnonzero(speed >= 0.5 * np.median(speed[moving]))
    if fast_enough.size == 0:
        return None
    picks = fast_enough[np.linspace(0, fast_enough.size - 1, candidates).astype(int)]
    best: tuple[tuple[int, float], int] | None = None
    for idx in dict.fromkeys(int(i) for i in picks):
        laps = lap_table(
            df, find_crossings(df, gate_at(df, idx, width_m), min_lap_s), tolerance
        )
        clean = clean_laps(laps)["time_s"]
        if len(clean) < 2:
            continue
        score = (len(clean), -float(clean.std() / clean.mean()))
        if best is None or score > best[0]:
            best = (score, idx)
    return best[1] if best else None


def lap_points(df: pd.DataFrame, lap: pd.Series) -> pd.DataFrame:
    """Track points inside one lap or pass, with distance and time from its start."""
    pts = df[(df["t"] >= lap["start_s"]) & (df["t"] <= lap["end_s"])].copy()
    d0 = float(np.interp(lap["start_s"], df["t"], df["dist"]))
    pts["lap_dist"] = pts["dist"] - d0
    pts["lap_t"] = pts["t"] - lap["start_s"]
    return pts


def lap_on_grid(df: pd.DataFrame, lap: pd.Series, grid_m: np.ndarray) -> pd.DataFrame:
    """A lap's time, speed, g, heart rate and position at fixed distances into it.

    Beyond the lap's own length the values are NaN, so laps of slightly
    different lengths can share one distance axis.
    """
    pts = lap_points(df, lap)
    d = np.maximum.accumulate(pts["lap_dist"].to_numpy())
    inside = grid_m <= d[-1]

    def at(col: str) -> np.ndarray:
        if col not in pts:
            return np.full(len(grid_m), np.nan)
        v = pts[col].astype(float).interpolate(limit_direction="both").to_numpy()
        out = np.interp(grid_m, d, v)
        out[~inside] = np.nan
        return out

    return pd.DataFrame(
        {
            "lap_dist": grid_m,
            "lap_t": at("lap_t"),
            "speed_kmh": at("speed_kmh"),
            "accel_g": at("accel_g"),
            "heart_rate": at("heart_rate"),
            "lat": at("lat"),
            "lon": at("lon"),
        }
    )


def format_time(seconds: float) -> str:
    """Format seconds as m:ss.s (or h:mm:ss.s for long laps)."""
    seconds = round(max(0.0, seconds), 1)  # so 59.96 shows as 1:00.0, not 0:60.0
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{int(h)}:{int(m):02d}:{s:04.1f}"
    return f"{int(m)}:{s:04.1f}"
