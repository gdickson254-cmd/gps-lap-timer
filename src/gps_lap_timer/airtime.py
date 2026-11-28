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


JUMP_TYPES = [
    "Tabletop",
    "Double",
    "Triple",
    "Step-up",
    "Step-down",
    "Single / kicker",
    "Roller / crest",
    "Not sure",
]


def jump_shape(video: VideoInfo, runs: pd.DataFrame, span_m: float = 30.0) -> dict:
    """A jump's shape from the camera's GPS height, averaged over every run.

    `runs` are one jump's airtimes from this video (video_t, air_s). Heights are
    relative to the take-off lip, by distance along the track from it. While
    airborne the camera follows the flight arc, so the useful parts are the
    approach (the face) and where the landing is relative to the lip. Averaging
    many laps cancels most of the GPS height noise.
    """
    g = video.gps
    if g.empty or runs.empty:
        return {}
    lat0 = np.radians(g["lat"].iloc[0])
    x = np.radians(g["lon"] - g["lon"].iloc[0]) * 6_371_000 * np.cos(lat0)
    y = np.radians(g["lat"] - g["lat"].iloc[0]) * 6_371_000
    dist = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    vt = g["video_t"].to_numpy()
    alt = g["alt_m"].to_numpy()
    grid = np.arange(-span_m, span_m + 0.01, 1.0)
    profiles, landings = [], []
    for r in runs.itertuples():
        d0 = np.interp(r.video_t, vt, dist)
        profiles.append(np.interp(d0 + grid, dist, alt) - np.interp(d0, dist, alt))
        landings.append(np.interp(r.video_t + r.air_s, vt, dist) - d0)
    prof = np.mean(profiles, axis=0)
    flight = float(np.mean(landings))
    land_h = float(np.interp(flight, grid, prof))
    before = prof[(grid >= -span_m) & (grid <= -2)]
    after = prof[(grid >= flight) & (grid <= flight + 20)]
    return {
        "flight_m": flight,
        "face_m": float(-before.min()) if len(before) else 0.0,  # rise up to the lip
        "landing_dh_m": land_h,  # + means the landing is higher than the lip
        "drop_after_m": float(land_h - after.min()) if len(after) else 0.0,
        "runs": len(runs),
        "grid_m": grid,
        "height_m": prof,
    }


def suggest_type(
    shape: dict, avg_air_s: float, length=lambda m: f"{m:.1f} m"
) -> tuple[str, str]:
    """Suggested jump type and the reason, from the measured shape.

    Height alone can't tell a tabletop from a double (both land about level
    with the lip; the difference is a gap you can only see), so those are
    suggested as tabletop for the rider to correct. `length` formats a
    distance in metres for the reason text (so it can follow display units).
    """
    if not shape:
        return "Not sure", "no camera GPS height for this jump"
    dh, face = shape["landing_dh_m"], shape["face_m"]
    if dh >= 0.5:
        return "Step-up", f"lands {length(dh)} higher than the lip"
    if face < 0.5 and avg_air_s < 0.35:
        return "Roller / crest", f"no real face ({length(face)}), short float"
    if dh <= -0.8:
        return "Step-down", f"lands {length(-dh)} lower than the lip"
    if dh <= -0.3 and shape["drop_after_m"] >= 2.5:
        return (
            "Step-down",
            f"lands onto a downhill ({length(shape['drop_after_m'])} drop)",
        )
    return "Tabletop", (
        f"lands about level with the lip ({'+' if dh >= 0 else '−'}{length(abs(dh))}) "
        f"after {length(shape['flight_m'])}: tabletop or double"
    )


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
