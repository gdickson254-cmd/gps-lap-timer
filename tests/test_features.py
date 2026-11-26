"""Heart rate & calories, starts, elevation crests, fastest line, track library."""

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from test_corners import LAT0, LON0, R, rounded_square, timed

from gps_lap_timer.body import hr_band_minutes, kcal_per_point, lap_body
from gps_lap_timer.coach import fastest_line, ideal_lap, split_marks, split_times
from gps_lap_timer.corners import find_corners
from gps_lap_timer.jumps import (
    align_offset,
    crest_laps,
    drift_correction,
    elevation_profile,
    find_crests,
    track_profile,
)
from gps_lap_timer.laps import add_metrics, gate_at
from gps_lap_timer.loader import load_gpx
from gps_lap_timer.nutrition import (
    fuel_notes,
    load_diary,
    load_garmin_day,
    local_offset,
    logged_timeline,
    meal_totals,
)
from gps_lap_timer.starts import find_starts, holeshot_times
from gps_lap_timer.tracks import (
    delete_track,
    index_for_line,
    line_at,
    load_tracks,
    match_track,
    save_track,
    session_for_track,
    track_history,
    track_laps,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
COS0 = math.cos(math.radians(LAT0))


def track_from(xs, ys, extra=None):
    rows = []
    for s, (x, y) in enumerate(zip(xs, ys, strict=True)):
        row = {
            "time": START + timedelta(seconds=s),
            "lat": LAT0 + math.degrees(y / R),
            "lon": LON0 + math.degrees(x / (R * COS0)),
        }
        if extra:
            row.update({k: v[s] for k, v in extra.items()})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ body
def test_calories_split_by_heart_rate_and_add_up():
    n = 200
    hr = [100] * 100 + [160] * 100  # second half much harder
    df = add_metrics(track_from(np.arange(n) * 5.0, np.zeros(n), {"heart_rate": hr}))
    kcal = kcal_per_point(df, 300)
    assert kcal.sum() == pytest.approx(300, rel=1e-6)
    assert kcal[100:].sum() > 1.8 * kcal[:100].sum()  # (160-45)/(100-45) ≈ 2.1

    spans = pd.DataFrame({"start_s": [0.0, 100.0], "end_s": [100.0, 199.0]})
    body = lap_body(df, spans, 300)
    assert body["avg_hr"].tolist() == pytest.approx([100, 160])
    assert body.loc[1, "kcal"] > body.loc[0, "kcal"]


def test_without_heart_rate_calories_split_by_time():
    n = 100
    df = add_metrics(track_from(np.arange(n) * 5.0, np.zeros(n)))
    kcal = kcal_per_point(df, 50)
    assert kcal[:50].sum() == pytest.approx(25, abs=1)
    assert hr_band_minutes(df).empty


def test_gpx_heart_rate_and_altitude_are_read():
    gpx = (
        b'<?xml version="1.0"?><gpx version="1.1" creator="t" '
        b'xmlns="http://www.topografix.com/GPX/1/1" '
        b'xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1">'
        b"<trk><trkseg>"
        b'<trkpt lat="41.3" lon="-92.6"><ele>230.5</ele><time>2026-01-01T00:00:00Z</time>'
        b"<extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>131</gpxtpx:hr>"
        b"</gpxtpx:TrackPointExtension></extensions></trkpt>"
        b'<trkpt lat="41.3001" lon="-92.6"><ele>231.0</ele><time>2026-01-01T00:00:01Z</time>'
        b"<extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>133</gpxtpx:hr>"
        b"</gpxtpx:TrackPointExtension></extensions></trkpt>"
        b"</trkseg></trk></gpx>"
    )
    df = load_gpx(gpx)
    assert df["heart_rate"].tolist() == [131, 133]
    assert df["alt_m"].tolist() == [230.5, 231.0]


# ------------------------------------------------------------------ starts
def test_start_from_standstill_is_timed_to_each_speed():
    # 10 s stopped, then +2 m/s every second up to 20 m/s, then cruise.
    speeds = [0.0] * 10 + [min(2.0 * k, 20.0) for k in range(1, 31)]
    xs = np.cumsum([0.0, *speeds[:-1]])
    df = add_metrics(track_from(xs, np.zeros(len(xs)), {"device_speed_ms": speeds}))
    starts = find_starts(df, [36.0, 54.0])  # 10 m/s and 15 m/s
    assert len(starts) == 1
    s = starts.iloc[0]
    assert s["stopped_s"] >= 9
    assert s["to_0_s"] == pytest.approx(4.0, abs=0.6)  # 1.4 m/s -> 10 m/s at 2 m/s²
    assert s["to_1_s"] == pytest.approx(6.5, abs=0.6)


def test_holeshot_timed_from_launch_to_the_line():
    speeds = [0.0] * 10 + [min(2.0 * k, 20.0) for k in range(1, 31)]
    xs = np.cumsum([0.0, *speeds[:-1]])
    df = add_metrics(track_from(xs, np.zeros(len(xs)), {"device_speed_ms": speeds}))
    starts = find_starts(df, [36.0])
    line_idx = int(
        np.argmin(np.abs(df["x"].to_numpy() - 150.0))
    )  # 150 m from the start
    timed_ = holeshot_times(df, starts, gate_at(df, line_idx))
    s = timed_.iloc[0]
    # Rolling at t≈9.7 s (passing 5 km/h); the track reaches 150 m at t=22 s.
    assert s["holeshot_s"] == pytest.approx(22 - s["launch_s"], abs=0.05)
    assert s["holeshot_m"] == pytest.approx(150, abs=1)
    assert u_mph(s["holeshot_kmh"]) == pytest.approx(44.7, abs=3)  # 20 m/s

    # A line the start never reaches: no holeshot time.
    behind = gate_at(df.assign(x=df["x"] + 5000), line_idx)
    assert np.isnan(holeshot_times(df, starts, behind)["holeshot_s"].iloc[0])


def u_mph(kmh: float) -> float:
    return kmh / 1.609344


def test_rolling_activity_has_no_starts():
    n = 120
    df = add_metrics(track_from(np.arange(n) * 8.0, np.zeros(n)))
    assert find_starts(df, [30.0]).empty


# ------------------------------------------------------------------ elevation
def test_hill_crest_found_on_every_lap():
    base = rounded_square(laps=4)[["time", "lat", "lon"]]
    df0 = add_metrics(base)
    # A 3 m high hill halfway up the second straight (x=135, y from 15 to 135).
    x, y = df0["x"].to_numpy(), df0["y"].to_numpy()
    alt = 230 + 3 * np.exp(-((np.hypot(x - 135, y - 75) / 25) ** 2))
    df = add_metrics(base.assign(alt_m=alt))
    _, clean = timed(df)
    crests = find_crests(df, clean.iloc[0])
    assert len(crests) == 1
    assert crests[0].height_m == pytest.approx(3, abs=0.8)
    per = crest_laps(df, clean, crests)
    assert per["seen"].all() and len(per) == len(clean)


def test_barometer_drift_between_laps_is_removed():
    """Real data: the same track read ~11 m lower 12 minutes later (pressure drift)."""
    base = rounded_square(laps=4)[["time", "lat", "lon"]]
    df0 = add_metrics(base)
    x, y = df0["x"].to_numpy(), df0["y"].to_numpy()
    hill = 3 * np.exp(-((np.hypot(x - 135, y - 75) / 25) ** 2))
    drift = -0.02 * df0["t"].to_numpy()  # sinking 1.2 m per minute
    df = add_metrics(base.assign(alt_m=230 + hill + drift))
    _, clean = timed(df)
    first = elevation_profile(df, clean.iloc[0])
    last = elevation_profile(df, clean.iloc[-1])
    # The drift is real: same ground, different reading.
    raw_gap = float(last["alt_m"].mean() - first["alt_m"].mean())
    assert raw_gap < -2
    # The control: the alignment finds it and removes it.
    shift = align_offset(last, first)
    assert shift == pytest.approx(raw_gap, abs=0.5)
    assert abs(float((last["alt_m"] - shift).mean() - first["alt_m"].mean())) < 0.5


def test_drift_within_a_lap_is_removed_and_track_profile_is_steady():
    base = rounded_square(laps=5)[["time", "lat", "lon"]]
    df0 = add_metrics(base)
    x, y = df0["x"].to_numpy(), df0["y"].to_numpy()
    hill = 3 * np.exp(-((np.hypot(x - 135, y - 75) / 25) ** 2))
    drift = -0.02 * df0["t"].to_numpy()  # keeps sinking during each lap too
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.3, len(df0))
    df = add_metrics(base.assign(alt_m=230 + hill + drift + noise))
    _, clean = timed(df)
    ref = elevation_profile(df, clean.iloc[0])
    last = elevation_profile(df, clean.iloc[-1])
    grid = np.arange(0, min(ref["lap_dist"].max(), last["lap_dist"].max()), 5.0)
    ref_on_grid = np.interp(grid, ref["lap_dist"], ref["alt_m"])

    def error(corrected) -> float:
        return float(
            np.abs(np.interp(grid, last["lap_dist"], corrected) - ref_on_grid).mean()
        )

    # Offset-only alignment leaves a tilt along the lap (drift builds during it)...
    offset_only = error(last["alt_m"] - align_offset(last, ref))
    # ...the slope fit takes that out too.
    with_slope = error(last["alt_m"] - drift_correction(last, ref))
    assert with_slope < offset_only
    assert with_slope < 0.5

    prof = track_profile(df, clean, clean.iloc[0])
    assert prof["laps"].max() == len(clean)
    # The hill is recovered: ~3 m above the flat parts, noise mostly averaged out.
    flat = prof["alt_m"].iloc[:3].mean()
    assert prof["alt_m"].max() - flat == pytest.approx(3, abs=0.8)


# ------------------------------------------------------------------ nutrition
def write_day(raw, day, entries, summary):
    import json

    (raw / "mfp" / "diary").mkdir(parents=True, exist_ok=True)
    (raw / "garmin" / "summary").mkdir(parents=True, exist_ok=True)
    (raw / "mfp" / "diary" / f"{day}.json").write_text(json.dumps(entries))
    (raw / "garmin" / "summary" / f"{day}.json").write_text(json.dumps(summary))


def entry(meal, pos, name, logged, kcal, carbs, protein, fat):
    return {
        "type": "food_entry",
        "meal_name": meal,
        "meal_position": pos,
        "food": {"brand_name": "Acme", "description": f"Acme - {name}"},
        "servings": 1,
        "created_at": logged,
        "nutritional_contents": {
            "energy": {"unit": "calories", "value": kcal},
            "carbohydrates": carbs,
            "protein": protein,
            "fat": fat,
        },
    }


def test_diary_loads_and_notes_flag_low_pre_ride_carbs(tmp_path):
    day = "2026-11-15"
    write_day(
        tmp_path,
        day,
        [
            entry("Breakfast", 0, "Eggs", "2026-11-15T19:49:18Z", 140, 0.5, 11, 9),
            entry("Lunch", 1, "Beef sticks", "2026-11-15T19:49:32Z", 155, 1, 10.5, 12),
            entry("Dinner", 2, "Pork loin", "2026-11-16T00:48:01Z", 625, 0, 98, 23),
            {"type": "exercise_entry"},  # ignored
        ],
        {
            "totalKilocalories": 4494,
            "wellnessStartTimeLocal": "2026-11-15T00:00:00.0",
            "wellnessStartTimeGmt": "2026-11-15T06:00:00.0",
        },
    )
    diary = load_diary(day, tmp_path)
    assert diary["item"].tolist() == [
        "Acme - Eggs",
        "Acme - Beef sticks",
        "Acme - Pork loin",
    ]
    g = load_garmin_day(day, tmp_path)
    assert local_offset(g) == pd.Timedelta(hours=-6)
    tl = logged_timeline(diary, local_offset(g))
    assert tl["logged_local"].iloc[0].strftime("%H:%M") == "13:49"
    totals = meal_totals(diary)
    assert totals["meal"].tolist() == ["Breakfast", "Lunch", "Dinner"]

    notes = fuel_notes(diary, g, pd.Timestamp("2026-11-15T20:04:00Z"), 284, 2.3)
    text = " ".join(notes)
    assert "about 3574 kcal short" in text
    assert "very little carbohydrate (2 g)" in text
    assert "slowed by 2.3s" in text
    assert "logged at the same moment" in text  # breakfast + lunch 14 s apart


def test_missing_diary_is_empty_not_an_error(tmp_path):
    assert load_diary("2026-01-01", tmp_path).empty
    assert load_garmin_day("2026-01-01", tmp_path)["total_kcal"] is None
    assert fuel_notes(
        load_diary("2026-01-01", tmp_path), {}, pd.Timestamp.now(tz="UTC"), None, None
    ) == ["Nothing was logged in MyFitnessPal for this day."]


# ------------------------------------------------------------------ fastest line
def test_fastest_line_uses_the_best_lap_for_each_piece():
    speeds = [5.0] * 20
    speeds[0 * 4 + 1] = 2.5  # lap 1 slow in bend 2
    speeds[2 * 4 + 3] = 2.5  # lap 3 slow in bend 4
    df = rounded_square(laps=5, corner_speeds=speeds)
    _, clean = timed(df)
    corners = find_corners(df, clean.iloc[1])
    marks = split_marks(df, clean, corners)
    splits = split_times(df, clean, corners)
    pieces = fastest_line(df, marks, splits)
    assert len(pieces) == len(splits.columns)
    assert sum(p["time_s"] for p in pieces) == pytest.approx(ideal_lap(splits))
    slow_corner_piece = next(p for p in pieces if p["segment"] == "Corner 2")
    assert slow_corner_piece["lap"] != clean.iloc[0]["lap"]
    assert all(len(p["points"]) >= 2 for p in pieces)


# ------------------------------------------------------------------ track library
def test_track_saved_on_one_activity_is_found_on_another(tmp_path):
    lib = tmp_path / "tracks.json"
    a = rounded_square(laps=4)
    line = line_at(a, 5)
    save_track({"name": "Test MX", "start": line, "width_m": 20}, lib)
    assert [t["name"] for t in load_tracks(lib)] == ["Test MX"]

    # A different session on the same track: started elsewhere on the loop.
    b = add_metrics(
        rounded_square(laps=3).iloc[20:].reset_index(drop=True)[["time", "lat", "lon"]]
    )
    track = match_track(b, load_tracks(lib))
    assert track and track["name"] == "Test MX"
    idx = index_for_line(b, track["start"])
    # The line lands on the same spot of the loop as where it was saved.
    north_m = math.radians(b["lat"][idx] - line["lat"]) * R
    east_m = math.radians(b["lon"][idx] - line["lon"]) * R * COS0
    assert math.hypot(north_m, east_m) < 15
    summary = session_for_track(b, track)
    assert summary["clean"] >= 1

    # Somewhere else entirely: not matched.
    far = b.assign(lat=b["lat"] + 0.05)
    assert (
        match_track(add_metrics(far[["time", "lat", "lon"]]), load_tracks(lib)) is None
    )

    # Riding it backwards doesn't match (lines count one direction).
    rev = b.iloc[::-1].reset_index(drop=True)
    rev = rev.assign(time=b["time"].to_numpy())
    assert (
        index_for_line(add_metrics(rev[["time", "lat", "lon"]]), track["start"]) is None
    )

    save_track({"name": "Test MX", "start": line, "width_m": 30}, lib)  # update
    assert load_tracks(lib)[0]["width_m"] == 30 and len(load_tracks(lib)) == 1
    delete_track("Test MX", lib)
    assert load_tracks(lib) == []


def test_track_history_and_leaderboard(tmp_path):
    a = rounded_square(laps=4)
    track = {"name": "T", "start": line_at(a, 5), "width_m": 20}
    files = {
        tmp_path / "2026-01-01_a.gpx": rounded_square(laps=4),
        tmp_path / "2026-01-08_b.gpx": rounded_square(laps=5, corner_speeds=[6.0] * 20),
    }
    for p in files:
        p.write_text("x")
    hist, leaders = track_history(
        list(files), track, load=lambda p: files[p], date_of=lambda p: p.name[:10]
    )
    assert hist["date"].tolist() == ["2026-01-01", "2026-01-08"]
    assert hist["best_s"].iloc[1] < hist["best_s"].iloc[0]  # faster bends, faster laps
    assert leaders["rank"].tolist() == list(range(1, len(leaders) + 1))
    assert leaders["date"].iloc[0] == "2026-01-08"
    assert len(leaders) <= 10


def test_track_laps_gathers_every_session_oldest_first(tmp_path):
    a = rounded_square(laps=4)
    track = {"name": "T", "start": line_at(a, 5), "width_m": 20}
    files = {
        tmp_path / "2026-01-08_b.gpx": rounded_square(laps=5, corner_speeds=[6.0] * 20),
        tmp_path / "2026-01-01_a.gpx": rounded_square(laps=4),
        tmp_path / "2026-01-01_c.gpx": rounded_square(laps=3),
    }
    laps = track_laps(
        list(files), track, load=lambda p: files[p], date_of=lambda p: p.name[:10]
    )
    assert [x["session"] for x in laps][:1] == ["2026-01-01 #1"]
    assert {x["session"] for x in laps} == {
        "2026-01-01 #1",
        "2026-01-01 #2",
        "2026-01-08 #1",
    }
    assert sum(x["session"] == "2026-01-08 #1" for x in laps) == 4  # 5 laps -> 4 full
    # Exactly one session best per session.
    for s in {x["session"] for x in laps}:
        assert sum(x["session_best"] for x in laps if x["session"] == s) == 1
    # The faster-cornering day has the fastest lap.
    assert min(laps, key=lambda x: x["time_s"])["date"] == "2026-01-08"


def test_corrupt_track_file_is_ignored(tmp_path):
    lib = tmp_path / "tracks.json"
    lib.write_text("{not json")
    assert load_tracks(lib) == []
