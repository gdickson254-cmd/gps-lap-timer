"""Jumps and airtime from the GoPro's accelerometer.

When the bike (and rider) leave the ground, everything is in free fall, so the
camera's total acceleration drops from ~1 g to near 0 g, then spikes on the
landing (2-6 g on real motocross data). The camera samples ~200 times a second,
so airtime is measured to a few hundredths of a second, whichever way the
camera is mounted (helmet or bike), because only the total is used.

Each airtime is placed on the track (from the synced GPS) and grouped by where
it happens on the lap, so the same jump can be compared lap after lap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gps_lap_timer.gopro import VideoInfo, video_to_ride

AIR_G = 0.35  # below this total acceleration counts as "in the air"
MIN_AIR_S = 0.2  # shorter dips are bumps and whoops, not jumps
MIN_SPEED_KMH = 15  # ignore a camera being dropped or carried
SAME_JUMP_M = 25  # airtimes this close along the lap are the same jump


def find_airtime(video: VideoInfo) -> pd.DataFrame:
    """Every airtime in the video: start (video seconds), duration, landing g."""
    cols = ["video_t", "air_s", "landing_g"]
    a = video.accel
    if a is None or len(a) < 100:
        return pd.DataFrame(columns=cols)
    t = a["video_t"].to_numpy()
    rate = len(t) / max(t[-1] - t[0], 1e-6)
    window = max(1, round(rate * 0.05))  # 50 ms average calms vibration
    g = pd.Series(a["g"].to_numpy()).rolling(window, center=True, min_periods=1).mean()
    g = g.to_numpy()
    low = g < AIR_G
    rows = []
    edges = np.flatnonzero(np.diff(np.r_[0, low.astype(int), 0]))
    for start, end in zip(edges[::2], edges[1::2], strict=True):  # end is exclusive
        air = t[end - 1] - t[start]
        if air < MIN_AIR_S:
            continue
        after = g[end : end + round(rate * 0.6)]
        rows.append(
            {
                "video_t": float(t[start]),
                "air_s": float(air),
                "landing_g": float(after.max()) if len(after) else np.nan,
            }
        )
    out = pd.DataFrame(rows, columns=cols)
    if out.empty or video.gps.empty:
        return out
    # Only while riding: speed from the camera's own GPS at takeoff.
    speed = np.interp(out["video_t"], video.gps["video_t"], video.gps["speed_ms"]) * 3.6
    return out[speed >= MIN_SPEED_KMH].reset_index(drop=True)


def place_jumps(
    airs: pd.DataFrame,
    video: VideoInfo,
    ride: pd.DataFrame,
    lag: float,
    laps: pd.DataFrame,
) -> pd.DataFrame:
    """Put each airtime on the ride: lap, distance into the lap, position, takeoff speed."""
    cols = [
        "lap", "ride_t", "lap_dist", "lat", "lon", "air_s", "landing_g", "takeoff_kmh",
        "video_t",
    ]  # fmt: skip
    if airs.empty or laps.empty:
        return pd.DataFrame(columns=cols)
    rt = video_to_ride(airs["video_t"].to_numpy(), video, ride, lag)
    t = ride["t"].to_numpy()
    rows = []
    for (_, air), when in zip(airs.iterrows(), rt, strict=True):
        if np.isnan(when):
            continue
        lap = laps[(laps["start_s"] <= when) & (laps["end_s"] > when)]
        if lap.empty:
            continue
        lap = lap.iloc[0]
        d0 = np.interp(lap["start_s"], t, ride["dist"])
        rows.append(
            {
                "lap": int(lap["lap"]),
                "ride_t": float(when),
                "lap_dist": float(np.interp(when, t, ride["dist"]) - d0),
                "lat": float(np.interp(when, t, ride["lat"])),
                "lon": float(np.interp(when, t, ride["lon"])),
                "air_s": air["air_s"],
                "landing_g": air["landing_g"],
                "takeoff_kmh": float(np.interp(when, t, ride["speed_kmh"])),
                "video_t": air["video_t"],
            }
        )
    return pd.DataFrame(rows, columns=cols)


def group_jumps(
    placed: pd.DataFrame, laps_filmed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group airtimes into jumps by where they happen on the lap.

    Returns (jumps, per_lap): one row per jump (where it is, how often you
    jumped it, best/average airtime, takeoff speed, landing), and `placed` with
    a `jump` number added.
    """
    if placed.empty:
        return pd.DataFrame(), placed.assign(jump=pd.Series(dtype=int))
    p = placed.sort_values("lap_dist").reset_index(drop=True)
    group, current, centre = [], 0, None
    for d in p["lap_dist"]:
        if centre is None or d - centre > SAME_JUMP_M:
            current += 1
            centre = d
        group.append(current)
    p["jump"] = group
    jumps = (
        p.groupby("jump")
        .agg(
            lap_dist=("lap_dist", "median"),
            lat=("lat", "median"),
            lon=("lon", "median"),
            times=("lap", "nunique"),
            best_air_s=("air_s", "max"),
            avg_air_s=("air_s", "mean"),
            avg_takeoff_kmh=("takeoff_kmh", "mean"),
            avg_landing_g=("landing_g", "mean"),
            max_landing_g=("landing_g", "max"),
        )
        .reset_index()
    )
    jumps["share"] = jumps["times"] / max(laps_filmed, 1)
    # Renumber in lap order, keeping jumps you hit on at least a third of laps.
    jumps = (
        jumps[jumps["share"] >= 1 / 3].sort_values("lap_dist").reset_index(drop=True)
    )
    renumber = {old: new for new, old in enumerate(jumps["jump"], start=1)}
    jumps["jump"] = jumps["jump"].map(renumber)
    p = p[p["jump"].isin(renumber)].assign(jump=lambda x: x["jump"].map(renumber))
    return jumps, p.sort_values(["lap", "lap_dist"]).reset_index(drop=True)
