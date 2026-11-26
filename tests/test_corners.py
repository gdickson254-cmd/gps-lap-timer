import math
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from gps_lap_timer.corners import corner_summary, corner_times, find_corners, lap_vs_lap
from gps_lap_timer.laps import (
    add_metrics,
    clean_laps,
    find_crossings,
    gate_at,
    lap_table,
)

LAT0, LON0, R = 41.3, -92.6, 6_371_000


def rounded_square(laps: int, corner_speeds: list[float] | None = None) -> pd.DataFrame:
    """Anticlockwise square: 120 m straights at 12 m/s, four 90° bends (radius 15 m).

    `corner_speeds` (m/s) sets the speed through each bend per lap, so tests can
    make one lap slower in one corner.
    """
    t, x, y, heading = 0.0, 0.0, 0.0, 0.0
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    cos0 = math.cos(math.radians(LAT0))

    def emit():
        rows.append(
            {
                "time": start + timedelta(seconds=t),
                "lat": LAT0 + math.degrees(y / R),
                "lon": LON0 + math.degrees(x / (R * cos0)),
            }
        )

    emit()
    for lap in range(laps):
        for k in range(4):
            # straight
            for _ in range(10):
                x += 12 * math.cos(heading)
                y += 12 * math.sin(heading)
                t += 1
                emit()
            # bend: 90° of a 15 m radius arc = 23.6 m
            v = corner_speeds[lap * 4 + k] if corner_speeds else 5.0
            arc, done = math.pi / 2 * 15, 0.0
            while done < arc - 1e-9:
                step = min(v, arc - done)
                dtheta = step / 15
                # chord along the arc
                x += 2 * 15 * math.sin(dtheta / 2) * math.cos(heading + dtheta / 2)
                y += 2 * 15 * math.sin(dtheta / 2) * math.sin(heading + dtheta / 2)
                heading += dtheta
                done += step
                t += step / v
                emit()
    return add_metrics(pd.DataFrame(rows))


def timed(df):
    laps = lap_table(df, find_crossings(df, gate_at(df, 5), min_lap_s=20))
    return laps, clean_laps(laps)


def test_finds_the_four_corners_with_direction_and_angle():
    df = rounded_square(laps=4)
    _, clean = timed(df)
    corners = find_corners(df, clean.iloc[0])
    assert len(corners) == 4
    for c in corners:
        assert c.turn_deg == pytest.approx(90, abs=20)  # + = left (anticlockwise)
        assert c.label.startswith("L")


def test_no_corners_on_a_straight_out_and_back():
    df = rounded_square(laps=3)
    _, clean = timed(df)
    lap = clean.iloc[0]
    # Only the first straight of the lap: no bend in it.
    straight = lap.copy()
    straight["end_s"] = lap["start_s"] + 4
    assert find_corners(df, straight) == []


def test_gps_wobble_at_walking_pace_is_not_a_corner():
    """Real-data bug: a slow walk with ~1.5 m between points gave 763 'corners'."""
    import numpy as np

    rng = np.random.default_rng(3)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    cos0 = math.cos(math.radians(LAT0))
    rows = []
    # A 200 m straight walked at 1.4 m/s, with ±1 m of GPS wobble on every point.
    for s in range(143):
        xm, ym = 1.4 * s, rng.normal(0, 1.0)
        rows.append(
            {
                "time": start + timedelta(seconds=s),
                "lat": LAT0 + math.degrees(ym / R),
                "lon": LON0 + math.degrees(xm / (R * cos0)),
            }
        )
    df = add_metrics(pd.DataFrame(rows))
    whole = pd.Series({"start_s": 0.0, "end_s": float(df["t"].iloc[-1])})
    # The bug is real: measured point to point, the wobble makes many "corners".
    assert len(find_corners(df, whole, step_m=1.0)) > 5
    # The control: measuring bends over smoothed 5 m steps sees a straight.
    assert len(find_corners(df, whole)) <= 1


def test_every_lap_is_timed_through_every_corner():
    df = rounded_square(laps=4)
    _, clean = timed(df)
    corners = find_corners(df, clean.iloc[0])
    times = corner_times(df, clean, corners)
    assert times.groupby("lap").size().tolist() == [4] * len(clean)
    # Identical laps -> identical corner times.
    assert times.groupby("corner")["time_s"].std().max() < 0.2


def test_slow_corner_shows_up_as_time_lost():
    speeds = [5.0] * 16
    speeds[2 * 4 + 1] = 2.5  # lap 3, second bend: half speed
    df = rounded_square(laps=4, corner_speeds=speeds)
    _, clean = timed(df)
    corners = find_corners(df, clean.iloc[0])
    times = corner_times(df, clean, corners)
    summary = corner_summary(times).set_index("corner")
    worst = summary["avg_loss_s"].idxmax()
    slow_lap = times.loc[times["time_s"].idxmax(), "lap"]
    diff = lap_vs_lap(times, slow_lap, int(clean.iloc[0]["lap"])).set_index("corner")
    assert diff.loc[worst, "delta_s"] > 3  # ~4.7 s at half speed vs ~2.4 s
    assert summary.loc[worst, "best_min_kmh"] > summary.loc[worst, "avg_min_kmh"]
