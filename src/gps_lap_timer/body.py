"""Heart rate and calories.

Garmin gives one calorie total for the whole activity (from its own model,
which knows your weight, age and fitness). To split that per lap, each second
gets a share weighted by heart rate above a resting-ish baseline, the shape of
the common heart-rate energy formulas (Keytel et al.): energy per minute rises
roughly in a straight line with heart rate. Per-lap calories are therefore an
estimate whose total always matches Garmin's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HR_BASELINE = 45.0  # bpm where the linear HR-energy line reaches ~zero
HR_BANDS = [(0, 100), (100, 120), (120, 140), (140, 160), (160, 250)]


def has_hr(df: pd.DataFrame) -> bool:
    return "heart_rate" in df and df["heart_rate"].notna().mean() > 0.5


def kcal_per_point(df: pd.DataFrame, total_kcal: float) -> np.ndarray:
    """Split `total_kcal` across the track's points (one value per row)."""
    dt = np.diff(df["t"].to_numpy(), append=df["t"].iloc[-1])
    dt = np.clip(dt, 0, 10)  # a long pause shouldn't soak up calories
    if has_hr(df):
        hr = df["heart_rate"].interpolate(limit_direction="both").to_numpy()
        weight = np.clip(hr - HR_BASELINE, 5, None) * dt
    else:
        weight = dt
    total_w = weight.sum()
    return total_kcal * weight / total_w if total_w > 0 else np.zeros(len(df))


def lap_body(
    df: pd.DataFrame, spans: pd.DataFrame, total_kcal: float | None
) -> pd.DataFrame:
    """Average/max heart rate and estimated calories for each lap (or pass)."""
    t = df["t"].to_numpy()
    hr = df["heart_rate"].to_numpy() if has_hr(df) else None
    kcal = kcal_per_point(df, total_kcal) if total_kcal else None
    rows = []
    for row in spans.itertuples():
        inside = (t >= row.start_s) & (t < row.end_s)
        rec = {"start_s": row.start_s}
        if hr is not None and inside.any():
            rec["avg_hr"] = float(np.nanmean(hr[inside]))
            rec["max_hr"] = float(np.nanmax(hr[inside]))
        if kcal is not None:
            rec["kcal"] = float(kcal[inside].sum())
        rows.append(rec)
    return pd.DataFrame(rows, index=spans.index)


def hr_band_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """Minutes spent in each heart-rate band."""
    if not has_hr(df):
        return pd.DataFrame(columns=["band", "minutes"])
    dt = np.clip(np.diff(df["t"].to_numpy(), append=df["t"].iloc[-1]), 0, 10)
    hr = df["heart_rate"].to_numpy()
    rows = []
    for lo, hi in HR_BANDS:
        mask = (hr >= lo) & (hr < hi)
        label = (
            f"under {hi}" if lo == 0 else (f"{lo}+" if hi >= 250 else f"{lo}–{hi - 1}")
        )
        rows.append({"band": f"{label} bpm", "minutes": float(dt[mask].sum() / 60)})
    return pd.DataFrame(rows)
