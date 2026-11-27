"""Combine a ride's watch data with GoPro GPS wherever the camera was filming.

Inside each stretch the GoPro recorded, its 10 Hz GPS (position and speed)
replaces the watch's 1 Hz track, shifted onto the watch's clock by the measured
GPS delay. Heart rate and altitude still come from the watch (the camera has no
heart rate, and the watch's barometer gives the smoother elevation), and the
watch covers everything the camera didn't film. Each point is tagged with its
`source`, so the app can say which laps were measured at 10 Hz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gps_lap_timer.gopro import VideoInfo

RAW = ["time", "lat", "lon", "alt_m", "device_speed_ms", "heart_rate"]
MAX_GAP_S = 2.0  # a pause in the camera's GPS longer than this ends a stretch
MAX_OFF_M = 25.0  # camera fixes this far from the watch are bad fixes: skip them


def fuse(watch: pd.DataFrame, videos: list[tuple[VideoInfo, float]]) -> pd.DataFrame:
    """A ride track using GoPro GPS where filmed and the watch elsewhere.

    `watch` is the loaded ride (only its raw columns are used); `videos` pairs
    each synced video with its watch GPS delay (seconds, from gopro.align).
    """
    w = watch.reindex(columns=RAW).copy()
    w["source"] = "watch"
    wt = (w["time"] - w["time"].iloc[0]).dt.total_seconds().to_numpy()
    cos0 = np.cos(np.radians(w["lat"].iloc[0]))
    pieces, windows = [], []
    for video, lag in videos:
        g = video.gps.dropna(subset=["utc"])
        if g.empty:
            continue
        cam_time = g["utc"] + pd.to_timedelta(lag, unit="s")
        ct = (cam_time - w["time"].iloc[0]).dt.total_seconds().to_numpy()
        inside = (ct >= wt[0]) & (ct <= wt[-1])
        if inside.sum() < 10:
            continue
        g, cam_time, ct = g[inside], cam_time[inside], ct[inside]
        # Skip camera fixes that disagree badly with the watch (GPS hiccups).
        off = np.hypot(
            (g["lat"].to_numpy() - np.interp(ct, wt, w["lat"])) * 111_320,
            (g["lon"].to_numpy() - np.interp(ct, wt, w["lon"])) * 111_320 * cos0,
        )
        good = off <= MAX_OFF_M
        g, cam_time, ct = g[good], cam_time[good], ct[good]
        if len(ct) < 10:
            continue
        piece = pd.DataFrame(
            {
                "time": cam_time.to_numpy(),
                "lat": g["lat"].to_numpy(),
                "lon": g["lon"].to_numpy(),
                "alt_m": np.interp(
                    ct,
                    wt,
                    w["alt_m"]
                    .astype(float)
                    .interpolate(limit_direction="both")
                    .to_numpy(),
                )
                if w["alt_m"].notna().any()
                else np.nan,
                "device_speed_ms": g["speed_ms"].to_numpy(),
                "heart_rate": np.interp(
                    ct,
                    wt,
                    w["heart_rate"]
                    .astype(float)
                    .interpolate(limit_direction="both")
                    .to_numpy(),
                )
                if w["heart_rate"].notna().any()
                else np.nan,
                "source": "gopro",
            }
        )
        pieces.append(piece)
        # Stretches of continuous camera GPS (split at gaps).
        breaks = np.flatnonzero(np.diff(ct) > MAX_GAP_S)
        starts = np.r_[ct[0], ct[breaks + 1]]
        ends = np.r_[ct[breaks], ct[-1]]
        windows.extend(zip(starts, ends, strict=True))
    if not pieces:
        out = w.copy()
        out.attrs = dict(watch.attrs)
        return out
    keep = np.ones(len(w), dtype=bool)
    for a, b in windows:
        keep &= ~((wt >= a) & (wt <= b))
    out = pd.concat([w[keep], *pieces], ignore_index=True)
    out = out.sort_values("time").drop_duplicates(subset="time").reset_index(drop=True)
    out.attrs = dict(watch.attrs)
    return out


def gopro_share(df: pd.DataFrame, start_s: float, end_s: float) -> float:
    """Fraction of a stretch of ride time measured by the GoPro (0..1)."""
    if "source" not in df:
        return 0.0
    inside = (df["t"] >= start_s) & (df["t"] <= end_s)
    if not inside.any():
        return 0.0
    span = df.loc[inside]
    cam = span["source"] == "gopro"
    if not cam.any():
        return 0.0
    # Time-weighted: camera points are 10x denser than watch points.
    dt = np.diff(span["t"].to_numpy(), append=span["t"].iloc[-1])
    return float(dt[cam.to_numpy()].sum() / max(dt.sum(), 1e-9))
