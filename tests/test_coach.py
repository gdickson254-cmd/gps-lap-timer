import itertools

import pandas as pd
import pytest
from test_corners import rounded_square, timed

from gps_lap_timer.coach import _speed_story, coach, ideal_lap, split_times
from gps_lap_timer.corners import corner_times, find_corners
from gps_lap_timer.units import US


def analyse(df):
    laps, clean = timed(df)
    corners = find_corners(df, clean.iloc[0])
    ctimes = corner_times(df, clean, corners)
    splits = split_times(df, clean, corners)
    return laps, clean, corners, ctimes, splits


def test_segments_add_up_to_the_lap_time():
    _, clean, corners, _, splits = analyse(rounded_square(laps=4))
    assert list(splits.columns)[:3] == ["Start → C1", "Corner 1", "C1 → C2"]
    assert len(splits.columns) == 2 * len(corners) + 1
    lap_times = clean.set_index("lap")["time_s"]
    assert splits.sum(axis=1).to_numpy() == pytest.approx(
        lap_times.to_numpy(), abs=0.01
    )


def test_ideal_lap_is_the_sum_of_best_segments():
    speeds = [5.0] * 20
    speeds[1 * 4 + 0] = 2.5  # lap 2 slow in one corner
    speeds[2 * 4 + 2] = 2.5  # lap 3 slow in another
    _, clean, _, _, splits = analyse(rounded_square(laps=5, corner_speeds=speeds))
    ideal = ideal_lap(splits)
    assert ideal == pytest.approx(splits.min().sum())
    assert ideal <= clean["time_s"].min() + 1e-9


def test_coach_points_at_the_corner_where_time_was_lost():
    speeds = [5.0] * 20
    speeds[2 * 4 + 1] = 2.0  # one very slow run through the second bend
    laps, clean, corners, ctimes, splits = analyse(
        rounded_square(laps=5, corner_speeds=speeds)
    )
    notes = coach(laps, clean, corners, ctimes, splits, US)
    chances = [n for n in notes if n.kind in ("corner", "straight")]
    slow_corner = int(ctimes.loc[ctimes["time_s"].idxmax(), "corner"])
    assert chances, "expected at least one opportunity"
    assert chances[0].title.startswith(f"Corner {slow_corner} ")
    assert all(a.gain_s >= b.gain_s for a, b in itertools.pairwise(chances))


def test_identical_laps_give_no_opportunities():
    laps, clean, corners, ctimes, splits = analyse(rounded_square(laps=5))
    notes = coach(laps, clean, corners, ctimes, splits, US)
    assert not [n for n in notes if n.kind in ("corner", "straight")]
    assert any(n.title == "Consistency is a strength" for n in notes)


@pytest.mark.parametrize(
    ("best", "typical", "expect"),
    [
        ((50, 35, 45), (50, 28, 44), "over-slowing"),
        ((50, 30, 48), (50, 30, 40), "drive out"),
        ((56, 30, 44), (48, 30, 44), "braking"),
        ((50, 30, 44), (50, 30, 44), "line"),
    ],
)
def test_speed_story_names_the_right_problem(best, typical, expect):
    def row(v):
        return pd.Series({"entry_kmh": v[0], "min_kmh": v[1], "exit_kmh": v[2]})

    text, facts = _speed_story(row(best), row(typical), US)
    assert expect in text
    assert len(facts) == 3 and "mph" in facts[0]


def test_fatigue_trend_and_too_few_laps():
    times = [60, 60.5, 60.2, 61, 62.5, 63, 63.4, 64]
    clean = pd.DataFrame({"lap": range(1, 9), "time_s": times, "status": "clean"})
    notes = coach(clean, clean, [], pd.DataFrame(), None, US)
    assert any(n.title == "You slowed down late in the session" for n in notes)

    few = clean.head(2)
    assert (
        coach(few, few, [], pd.DataFrame(), None, US)[0].title == "Not enough laps yet"
    )
