"""Start analysis: every launch from a standstill, and how quickly you got up to speed.

A start is a stop (below `stopped_kmh` for at least `min_stop_s`) followed by
reaching `go_kmh`. The launch moment is when speed first passes `go_kmh`;
times to each target speed are interpolated between the once-a-second points,
so they're good to a few tenths. A gate drop or reaction time needs a far
faster sensor than a watch, so this doesn't try.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cross_time(t: np.ndarray, s: np.ndarray, start: int, level: float) -> float | None:
    """Interpolated time speed first reaches `level` at or after index `start`."""
    above = np.flatnonzero(s[start:] >= level)
    if not above.size:
        return None
    j = start + int(above[0])
    if j == 0 or s[j - 1] >= level:
        return float(t[j])
    frac = (level - s[j - 1]) / (s[j] - s[j - 1])
    return float(t[j - 1] + frac * (t[j] - t[j - 1]))


def holeshot_times(
    df: pd.DataFrame, starts: pd.DataFrame, line, max_s: float = 60.0
) -> pd.DataFrame:
    """Add each start's time from launch to the holeshot line (usually the first
    turn), with speed and distance there. `line` is a Gate from laps.gate_at.

    A start that doesn't reach the line within `max_s` seconds (a practice
    start that turned off, say) gets NaN.
    """
    from gps_lap_timer.laps import find_crossings  # local: avoid an import cycle

    out = starts.copy()
    if out.empty:
        return out.assign(holeshot_s=[], holeshot_kmh=[], holeshot_m=[])
    t = df["t"].to_numpy()
    speed = df["speed_kmh"].to_numpy()
    dist = df["dist"].to_numpy()
    crossings = np.array(find_crossings(df, line, min_lap_s=1.0, min_away_m=0.0))
    secs, kmh, metres = [], [], []
    for launch in out["launch_s"]:
        hit = crossings[(crossings > launch) & (crossings <= launch + max_s)]
        if not hit.size:
            secs.append(np.nan)
            kmh.append(np.nan)
            metres.append(np.nan)
            continue
        at = float(hit[0])
        secs.append(at - launch)
        kmh.append(float(np.interp(at, t, speed)))
        metres.append(float(np.interp(at, t, dist) - np.interp(launch, t, dist)))
    return out.assign(holeshot_s=secs, holeshot_kmh=kmh, holeshot_m=metres)


def find_starts(
    df: pd.DataFrame,
    targets_kmh: list[float],
    stopped_kmh: float = 3.0,
    min_stop_s: float = 3.0,
    go_kmh: float = 5.0,
    max_launch_s: float = 30.0,
) -> pd.DataFrame:
    """One row per start: when, time to each target speed, distance, top speed in 10 s."""
    t = df["t"].to_numpy()
    s = df["speed_kmh"].to_numpy()
    dist = df["dist"].to_numpy()
    rows = []
    i, n = 0, len(df)
    while i < n:
        if s[i] >= stopped_kmh:
            i += 1
            continue
        j = i
        while j + 1 < n and s[j + 1] < stopped_kmh:
            j += 1
        stopped_for = t[j] - t[i]
        i = j + 1
        if stopped_for < min_stop_s or i >= n:
            continue
        launch = _cross_time(t, s, j, go_kmh)
        if launch is None:
            break
        row = {"stopped_s": stopped_for, "launch_s": launch}
        reached_any = False
        for k, target in enumerate(targets_kmh):
            hit = _cross_time(t, s, j, target)
            ok = hit is not None and hit - launch <= max_launch_s
            # Only count it if you didn't stop again on the way.
            if ok:
                between = (t > launch) & (t < hit)
                ok = not (s[between] < stopped_kmh).any()
            row[f"to_{k}_s"] = hit - launch if ok else np.nan
            row[f"to_{k}_m"] = (
                float(np.interp(hit, t, dist) - np.interp(launch, t, dist))
                if ok
                else np.nan
            )
            reached_any |= ok
        window = (t >= launch) & (t <= launch + 10)
        row["top_10s_kmh"] = float(s[window].max()) if window.any() else np.nan
        if reached_any:
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out.insert(0, "start", range(1, len(out) + 1))
    return out
