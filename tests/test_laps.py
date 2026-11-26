import io
import math
import zipfile
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from gps_lap_timer.demo import demo_gpx
from gps_lap_timer.laps import (
    add_metrics,
    auto_gate,
    find_crossings,
    format_time,
    gate_at,
    lap_table,
    section_passes,
)
from gps_lap_timer.loader import list_activities, load_gpx, load_track

LAT0, LON0 = 51.5, -0.12
R = 6_371_000


def circle_track(
    laps: int, seconds_per_lap: int, radius_m: float = 50.0
) -> pd.DataFrame:
    """A perfect circle walked anticlockwise at a constant pace, 1 point per second."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for s in range(laps * seconds_per_lap + 1):
        theta = 2 * math.pi * s / seconds_per_lap
        x, y = radius_m * math.cos(theta), radius_m * math.sin(theta)
        rows.append(
            {
                "time": start + timedelta(seconds=s),
                "lat": LAT0 + math.degrees(y / R),
                "lon": LON0 + math.degrees(x / (R * math.cos(math.radians(LAT0)))),
            }
        )
    return add_metrics(pd.DataFrame(rows))


def test_counts_each_lap_and_times_it():
    df = circle_track(laps=4, seconds_per_lap=120)
    gate = gate_at(df, 30)  # a quarter of the way round lap 1
    laps = lap_table(df, find_crossings(df, gate))
    assert len(laps) == 3  # 4 crossings of the line -> 3 complete laps
    assert laps["time_s"].tolist() == pytest.approx([120, 120, 120], abs=0.01)
    assert laps["distance_m"].iloc[0] == pytest.approx(2 * math.pi * 50, rel=0.01)


def test_crossing_time_is_interpolated_between_points():
    df = circle_track(laps=3, seconds_per_lap=100)
    gate = gate_at(df, 10)
    crossings = find_crossings(df, gate)
    assert crossings[:3] == pytest.approx([10, 110, 210], abs=0.05)


def test_ignores_crossings_in_the_wrong_direction():
    df = circle_track(laps=3, seconds_per_lap=100)
    reverse = df.iloc[::-1].reset_index(drop=True)
    # Same physical line, but direction of travel taken from the forward track.
    gate = gate_at(df, 10)
    assert find_crossings(reverse.assign(t=df["t"]), gate) == []


def test_min_lap_time_suppresses_jitter_at_the_line():
    df = circle_track(laps=3, seconds_per_lap=100)
    gate = gate_at(df, 10)
    assert len(find_crossings(df, gate, min_lap_s=150)) == 2  # every other crossing


def test_demo_track_has_laps():
    df = add_metrics(load_gpx(demo_gpx(laps=5)))
    laps = lap_table(df, find_crossings(df, gate_at(df, 50), min_lap_s=30))
    assert len(laps) == 4
    assert (laps["time_s"] > 200).all()


def test_rejects_unknown_file_type():
    with pytest.raises(ValueError, match="Unsupported"):
        load_track("ride.tcx", b"")


def test_loads_activity_from_garmin_export_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("123456789_ACTIVITY.gpx", demo_gpx(laps=2))
    df = load_track("123456789.zip", buf.getvalue())
    assert len(df) > 100


def test_zip_without_activity_is_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "nothing here")
    with pytest.raises(ValueError, match="doesn't contain"):
        load_track("x.zip", buf.getvalue())


def test_list_activities_finds_supported_files_only(tmp_path):
    (tmp_path / "a.gpx").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.FIT").write_text("x")
    (tmp_path / "notes.txt").write_text("x")
    names = sorted(p.name for p in list_activities(tmp_path))
    assert names == ["a.gpx", "b.FIT"]


def test_list_activities_sorts_by_activity_date_in_name(tmp_path):
    # Downloaded together (same file time), but activity dates differ.
    for name in (
        "2026-10-31_walking_x_100.zip",
        "2026-11-15_running_x_201.zip",
        "2026-11-15_running_x_305.zip",
        "2026-11-14_walking_x_150.zip",
    ):
        (tmp_path / name).write_text("x")
    assert [p.name[:14] + p.name[-7:] for p in list_activities(tmp_path)] == [
        "2026-11-15_run305.zip",
        "2026-11-15_run201.zip",
        "2026-11-14_wal150.zip",
        "2026-10-31_wal100.zip",
    ]
    assert list_activities(tmp_path / "missing") == []


def circle_with_pit_stop(laps: int = 5, seconds_per_lap: int = 60, stop_s: int = 120):
    """Circle laps, with a long stop part-way round lap 2 (like pulling into the pits)."""
    base = circle_track(laps, seconds_per_lap)[["time", "lat", "lon"]]
    stop_at = int(seconds_per_lap * 1.5)
    before, after = base.iloc[: stop_at + 1], base.iloc[stop_at + 1 :].copy()
    parked = pd.DataFrame(
        {
            "time": [
                before["time"].iloc[-1] + timedelta(seconds=s)
                for s in range(1, stop_s + 1)
            ],
            "lat": before["lat"].iloc[-1],
            "lon": before["lon"].iloc[-1],
        }
    )
    after["time"] = after["time"] + timedelta(seconds=stop_s)
    return add_metrics(pd.concat([before, parked, after], ignore_index=True))


def test_slow_lap_is_flagged_and_excluded_from_best():
    df = circle_with_pit_stop()
    laps = lap_table(df, find_crossings(df, gate_at(df, 10)))
    assert laps["status"].tolist() == ["clean", "slow", "clean", "clean"]
    assert laps.loc[1, "time_s"] == pytest.approx(180, abs=1)
    assert laps.loc[laps["status"] == "clean", "gap_to_best_s"].max() < 0.5


def test_short_lap_is_flagged():
    df = circle_track(laps=5, seconds_per_lap=60)
    crossings = find_crossings(df, gate_at(df, 10))
    crossings.insert(2, crossings[1] + 20)  # a fake extra crossing 20 s into lap 2
    laps = lap_table(df, crossings)
    assert "short" in laps["status"].tolist()


def test_auto_gate_finds_laps_and_avoids_the_stop():
    df = circle_with_pit_stop()
    idx = auto_gate(df, min_lap_s=20)
    assert idx is not None
    assert df["speed_kmh"].iloc[idx] > 1  # not placed where the rider was parked
    laps = lap_table(df, find_crossings(df, gate_at(df, idx), min_lap_s=20))
    assert (laps["status"] == "clean").sum() >= 3


def test_gps_wobble_while_parked_on_the_line_adds_no_laps():
    """Real-data bug: a bike parked by the line 'crossed' it every ~40 s via GPS wobble."""
    base = circle_track(laps=4, seconds_per_lap=60)
    gate_idx = 10
    on_line = base.iloc[gate_idx]
    # Park just before the line for 5 min, jittering ±3 m across it in the travel direction.
    theta = 2 * math.pi * gate_idx / 60
    tx, ty = -math.sin(theta), math.cos(theta)  # travel direction on the circle
    cos0 = math.cos(math.radians(LAT0))
    parked = []
    for s in range(1, 301):
        offset = 3.0 if (s // 20) % 2 else -3.0  # step across the line every 20 s
        parked.append(
            {
                "time": on_line["time"] + timedelta(seconds=s),
                "lat": on_line["lat"] + math.degrees(ty * offset / R),
                "lon": on_line["lon"] + math.degrees(tx * offset / (R * cos0)),
            }
        )
    before = base.iloc[: gate_idx + 1][["time", "lat", "lon"]]
    after = base.iloc[gate_idx + 1 :][["time", "lat", "lon"]].copy()
    after["time"] = after["time"] + timedelta(seconds=300)
    df = add_metrics(
        pd.concat([before, pd.DataFrame(parked), after], ignore_index=True)
    )
    gate = gate_at(base, gate_idx)

    # The attack is real: with no distance rule, the wobble makes extra laps.
    assert len(find_crossings(df, gate, min_lap_s=30, min_away_m=0)) > 4
    # The control: requiring real distance between crossings removes them.
    laps = lap_table(df, find_crossings(df, gate, min_lap_s=30))
    # Crossings at 10 s, then (after the 300 s stop) 370, 430, 490 s: 3 real laps.
    assert laps["time_s"].tolist() == pytest.approx([360, 60, 60], abs=1)
    assert laps["status"].tolist() == ["slow", "clean", "clean"]
    assert laps["distance_m"].min() > 250


def test_lap_far_shorter_in_distance_is_flagged_short():
    df = circle_track(laps=5, seconds_per_lap=60)
    crossings = find_crossings(df, gate_at(df, 10))
    laps = lap_table(df, crossings)
    laps_cut = lap_table(df, [*crossings[:2], crossings[1] + 50, *crossings[2:]])
    assert (laps["status"] == "clean").all()
    assert "short" in laps_cut["status"].tolist()


def test_section_times_every_pass_from_start_to_end_line():
    df = circle_track(laps=4, seconds_per_lap=120)
    passes = section_passes(df, gate_at(df, 10), gate_at(df, 40))
    assert len(passes) == 4  # every lap goes through the section once
    assert passes["time_s"].tolist() == pytest.approx([30] * 4, abs=0.05)
    assert passes["start_s"].tolist() == pytest.approx([10, 130, 250, 370], abs=0.05)
    assert passes["distance_m"].iloc[0] == pytest.approx(2 * math.pi * 50 / 4, rel=0.02)


def test_section_pass_uses_latest_start_and_drops_unfinished_ones():
    """Start crossed, track leaves without reaching the end, comes back later."""
    # Out-and-back along y=0 (east then west), then a full run east past x=200.
    start = datetime(2026, 1, 1, tzinfo=UTC)
    xs = [*range(0, 101, 5), *range(100, -1, -5), *range(0, 251, 5)]
    cos0 = math.cos(math.radians(LAT0))
    rows = []
    for s, xm in enumerate(xs):
        rows.append(
            {
                "time": start + timedelta(seconds=s),
                "lat": LAT0 + math.degrees((0.5 if s > 20 else 0.0) / R),
                "lon": LON0 + math.degrees(xm / (R * cos0)),
            }
        )
    df = add_metrics(pd.DataFrame(rows))
    start_gate = gate_at(df, 10)  # x=50, heading east
    end_gate = gate_at(df, len(xs) - 11)  # x=200, heading east: only the last run
    passes = section_passes(df, start_gate, end_gate)
    assert len(passes) == 1
    # The first eastward crossing of the start never reached the end line.
    assert passes["start_s"].iloc[0] > 40
    assert passes["time_s"].iloc[0] == pytest.approx(30, abs=0.5)  # 150 m at 5 m/s


def test_section_with_unreached_end_has_no_passes():
    df = circle_track(laps=3, seconds_per_lap=60)
    far_away = gate_at(df.assign(x=df["x"] + 1000), 20)
    assert section_passes(df, gate_at(df, 10), far_away).empty


def test_auto_gate_gives_up_on_a_straight_line():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = [
        {"time": start + timedelta(seconds=s), "lat": LAT0 + s * 1e-5, "lon": LON0}
        for s in range(300)
    ]
    assert auto_gate(add_metrics(pd.DataFrame(rows))) is None


def test_stuck_watch_speed_is_replaced_by_gps_speed():
    """Real data: the watch read 3.8 m/s for 4 s while the positions moved ~14 m/s."""
    start = datetime(2026, 1, 1, tzinfo=UTC)
    cos0 = math.cos(math.radians(LAT0))
    speed = [14.0] * 30
    speed[12:16] = [3.8] * 4  # the glitch
    rows = [
        {
            "time": start + timedelta(seconds=s),
            "lat": LAT0,
            "lon": LON0 + math.degrees(14.0 * s / (R * cos0)),
            "device_speed_ms": speed[s],
        }
        for s in range(30)
    ]
    df = add_metrics(pd.DataFrame(rows))
    # The glitch is real in the input...
    assert min(speed) == 3.8
    # ...and the check catches it: speed stays ~14 m/s (50 km/h) throughout.
    assert df["speed_glitch"].iloc[12:16].all()
    assert not df["speed_glitch"].iloc[2:10].any()
    assert df["speed_kmh"].iloc[2:28].min() > 45


def test_ride_csv_round_trip_keeps_only_ride_data():
    from gps_lap_timer.loader import load_csv, to_ride_csv

    raw = load_gpx(demo_gpx(laps=2))
    raw = raw.assign(heart_rate=120.0, alt_m=230.0, device_speed_ms=1.4)
    raw.attrs["calories"] = 284.0
    raw.attrs["owner_weight_kg"] = 90  # anything else about the rider is not written
    text = to_ride_csv(raw)
    assert "owner" not in text and "90" not in text.splitlines()[1]
    back = load_csv(text.encode())
    assert back.attrs["calories"] == 284.0
    assert len(back) == len(raw)
    assert back["lat"].round(6).tolist() == raw["lat"].round(6).tolist()
    assert (back["heart_rate"] == 120).all()
    assert load_track("x.csv", text.encode()).shape == back.shape


def test_ride_csv_rejects_other_csvs():
    from gps_lap_timer.loader import load_csv

    with pytest.raises(ValueError, match="Not a gps-lap-timer ride CSV"):
        load_csv(b"a,b\n1,2\n")


def test_format_time():
    assert format_time(59.96) == "1:00.0"
    assert format_time(83.44) == "1:23.4"
    assert format_time(3725) == "1:02:05.0"
