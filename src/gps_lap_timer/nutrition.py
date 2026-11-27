"""Food & fuel: what was logged in MyFitnessPal on the day of a ride, and when.

Reads the raw files the garmin-connect project already downloads (no network):
    <raw>/mfp/diary/YYYY-MM-DD.json      MyFitnessPal food entries
    <raw>/garmin/summary/YYYY-MM-DD.json Garmin daily summary (calories burned)
<raw> defaults to ../garmin-connect/data/raw next to this project; set
GPS_LAP_TIMER_FOOD_DIR to point elsewhere.

Important: MyFitnessPal records when an item was *logged*, not when it was
eaten. Times here are logging times; the meal name (Breakfast, Lunch, ...) is
the better hint for when you actually ate.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NUTRIENTS = {
    "energy": "kcal",
    "carbohydrates": "carbs_g",
    "protein": "protein_g",
    "fat": "fat_g",
    "sugar": "sugar_g",
    "fiber": "fiber_g",
    "sodium": "sodium_mg",
}


def food_dir() -> Path:
    default = PROJECT_ROOT.parent / "garmin-connect" / "data" / "raw"
    return Path(os.environ.get("GPS_LAP_TIMER_FOOD_DIR", default))


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _value(nutrients: dict, key: str) -> float:
    v = nutrients.get(key)
    if isinstance(v, dict):
        v = v.get("value")
    try:
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def load_diary(day: str, raw: Path | None = None) -> pd.DataFrame:
    """One row per food logged for `day` (YYYY-MM-DD). Empty if nothing was synced."""
    raw = raw or food_dir()
    entries = _read(raw / "mfp" / "diary" / f"{day}.json") or []
    rows = []
    for e in entries:
        if not isinstance(e, dict) or e.get("type", "food_entry") != "food_entry":
            continue
        food = e.get("food") or {}
        n = e.get("nutritional_contents") or {}
        name = " ".join(
            s for s in (food.get("brand_name"), food.get("description")) if s
        ).strip()
        # Brands often repeat in the description ("Acme Acme - Eggs").
        brand = (food.get("brand_name") or "").strip()
        if brand and name.startswith(f"{brand} {brand}"):
            name = name[len(brand) + 1 :]
        row = {
            "meal": e.get("meal_name") or "Other",
            "meal_order": e.get("meal_position", 9),
            "item": name or "(unnamed food)",
            "servings": e.get("servings"),
            "logged_utc": pd.to_datetime(
                e.get("created_at"), utc=True, errors="coerce"
            ),
        }
        row.update({col: _value(n, key) for key, col in NUTRIENTS.items()})
        rows.append(row)
    cols = ["meal", "meal_order", "item", "servings", "logged_utc", *NUTRIENTS.values()]
    return pd.DataFrame(rows, columns=cols)


def load_garmin_day(day: str, raw: Path | None = None) -> dict[str, Any]:
    """Calories burned that day and the local time zone offset, from Garmin's summary."""
    raw = raw or food_dir()
    s = _read(raw / "garmin" / "summary" / f"{day}.json") or {}
    out: dict[str, Any] = {
        "total_kcal": s.get("totalKilocalories"),
        "active_kcal": s.get("activeKilocalories"),
        "bmr_kcal": s.get("bmrKilocalories"),
        "consumed_kcal": s.get("consumedKilocalories"),
        "utc_offset": None,
    }
    local, gmt = s.get("wellnessStartTimeLocal"), s.get("wellnessStartTimeGmt")
    if local and gmt:
        try:
            out["utc_offset"] = datetime.fromisoformat(local) - datetime.fromisoformat(
                gmt
            )
        except ValueError:
            pass
    return out


def local_offset(garmin_day: dict[str, Any]) -> timedelta:
    """Garmin's offset for that day if known, else this computer's current one."""
    if garmin_day.get("utc_offset") is not None:
        return garmin_day["utc_offset"]
    return datetime.now().astimezone().utcoffset() or timedelta(0)


def meal_totals(diary: pd.DataFrame) -> pd.DataFrame:
    if diary.empty:
        return pd.DataFrame()
    cols = list(NUTRIENTS.values())
    out = diary.groupby(["meal_order", "meal"], as_index=False)[cols].sum()
    first = diary.groupby("meal")["logged_utc"].min()
    out["first_logged_utc"] = out["meal"].map(first)
    return (
        out.sort_values("meal_order").drop(columns="meal_order").reset_index(drop=True)
    )


def fuel_notes(
    diary: pd.DataFrame,
    garmin_day: dict[str, Any],
    ride_start_utc: pd.Timestamp,
    ride_kcal: float | None,
    late_fade_s: float | None,
) -> list[str]:
    """Plain-English notes about the day's food around the ride.

    General sports-nutrition context only, not medical advice: the numbers come
    from what was logged, so anything not logged isn't counted.
    """
    notes: list[str] = []
    if diary.empty:
        return ["Nothing was logged in MyFitnessPal for this day."]

    eaten = float(diary["kcal"].sum())
    burned = garmin_day.get("total_kcal")
    if burned:
        gap = burned - eaten
        if gap > 500:
            notes.append(
                f"You logged {eaten:.0f} kcal and Garmin estimates you burned {burned:.0f} "
                f"kcal: about {gap:.0f} kcal short. On a riding day a gap that big can "
                "leave you flat later in the day and slow recovery for the next ride."
            )
        elif gap < -500:
            notes.append(
                f"You logged {eaten:.0f} kcal against about {burned:.0f} burned: "
                f"{-gap:.0f} kcal over."
            )
        else:
            notes.append(
                f"You logged {eaten:.0f} kcal against about {burned:.0f} burned: close to "
                "balanced."
            )
    if ride_kcal:
        notes.append(
            f"This ride alone used about {ride_kcal:.0f} kcal (Garmin's figure)."
        )

    before = diary[diary["logged_utc"] <= ride_start_utc]
    pre_meals = sorted(set(before["meal"]))
    carbs_before = float(before["carbs_g"].sum())
    if before.empty:
        notes.append(
            "Nothing was logged before the ride started. If you did eat, logging it "
            "beforehand would let this check your pre-ride fuel."
        )
    else:
        notes.append(
            f"Logged before the ride ({', '.join(pre_meals)}): "
            f"{before['kcal'].sum():.0f} kcal, {carbs_before:.0f} g carbs, "
            f"{before['protein_g'].sum():.0f} g protein."
        )
        if carbs_before < 30:
            fade = (
                f" Your laps also slowed by {late_fade_s:.1f}s late in the session; low "
                "fuel is one possible reason."
                if late_fade_s and late_fade_s >= 1.0
                else ""
            )
            notes.append(
                f"That's very little carbohydrate ({carbs_before:.0f} g) before riding. "
                "Carbs are the main fuel for hard, stop-start efforts like motocross; a "
                "carb-based meal or snack a few hours before riding usually helps you "
                "hold pace." + fade
            )

    protein = float(diary["protein_g"].sum())
    notes.append(f"Protein for the day: {protein:.0f} g.")

    firsts = diary.dropna(subset=["logged_utc"]).groupby("meal")["logged_utc"].min()
    if len(firsts) >= 2:
        gaps = firsts.sort_values().diff().dropna()
        if (gaps < pd.Timedelta(minutes=2)).any():
            notes.append(
                "Several meals were logged at the same moment, so the times show when "
                "you caught up on logging, not when you ate. Logging as you eat would "
                "make this timeline exact."
            )
    return notes


def ride_day(ride_start_utc: pd.Timestamp, raw: Path | None = None) -> tuple[str, dict]:
    """The local calendar day of a ride and Garmin's summary for it."""
    guess = (ride_start_utc + local_offset({})).strftime("%Y-%m-%d")
    g = load_garmin_day(guess, raw)
    day = (ride_start_utc + local_offset(g)).strftime("%Y-%m-%d")
    if day != guess:
        g = load_garmin_day(day, raw)
    return day, g


def food_summary(
    ride_start_utc: pd.Timestamp, raw: Path | None = None
) -> dict[str, Any]:
    """The day's logged food and Garmin's calories burned, for storing with a ride."""
    day, g = ride_day(ride_start_utc, raw)
    diary = load_diary(day, raw)
    if diary.empty:
        return {"day_burned_kcal": g.get("total_kcal")}
    before = diary[diary["logged_utc"] <= ride_start_utc]
    return {
        "food_kcal": float(diary["kcal"].sum()),
        "food_carbs_g": float(diary["carbs_g"].sum()),
        "food_protein_g": float(diary["protein_g"].sum()),
        "carbs_before_ride_g": float(before["carbs_g"].sum()),
        "day_burned_kcal": g.get("total_kcal"),
    }


def logged_timeline(diary: pd.DataFrame, offset: timedelta) -> pd.DataFrame:
    """Diary rows with a local logging time, for charting."""
    out = diary.copy()
    out["logged_local"] = (out["logged_utc"] + offset).dt.tz_localize(None)
    return out
