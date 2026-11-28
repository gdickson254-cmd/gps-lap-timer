"""Using GoPro data in the analysis: combining it with the watch, and airtime.

Built on synthetic GoPro files (see test_video.write_gopro_mp4).
"""

import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_corners import timed
from test_video import ride_at, write_gopro_mp4

from gps_lap_timer.airtime import find_airtime, group_jumps, place_jumps
from gps_lap_timer.analysis import Settings, analyse, ride_summary
from gps_lap_timer.fuse import fuse, gopro_share
from gps_lap_timer.gopro import align, read_video
from gps_lap_timer.laps import add_metrics

START = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)


def jumps_at(seconds_into_lap: list[float], lap_s: float, air_s: float = 0.6):
    """Total g over time: ~1 g riding, near 0 g in the air, a 4 g landing spike."""

    def accel(t: np.ndarray) -> np.ndarray:
        g = np.ones_like(t)
        phase = np.mod(t, lap_s)
        for at in seconds_into_lap:
            in_air = (phase >= at) & (phase < at + air_s)
            g[in_air] = 0.05
            landing = (phase >= at + air_s) & (phase < at + air_s + 0.1)
            g[landing] = 4.0
        return g

    return accel


# ------------------------------------------------------------------ combining
def test_gopro_gps_replaces_the_watch_where_filmed_only(tmp_path):
    watch = ride_at(START, laps=5).assign(heart_rate=150.0, alt_m=230.0)
    watch.attrs["calories"] = 300.0
    # The camera filmed only the middle of the ride.
    t_end = watch["t"].iloc[-1]
    middle = watch[(watch["t"] > t_end * 0.3) & (watch["t"] < t_end * 0.7)]
    cam_start = middle["time"].iloc[0].to_pydatetime()
    write_gopro_mp4(
        tmp_path / "v.mp4",
        cam_start,
        middle.assign(t=middle["t"] - middle["t"].iloc[0]),
    )
    video = read_video(tmp_path / "v.mp4")
    lag, spread = align(video, watch)
    assert spread < 2
    fused = add_metrics(fuse(watch, [(video, lag)]))

    assert fused.attrs["calories"] == 300.0  # Garmin's total is kept
    assert (fused["heart_rate"] == 150).all()  # heart rate still from the watch
    src = fused.set_index("t")["source"]
    assert (src[src.index < t_end * 0.25] == "watch").all()
    assert (
        src[(src.index > t_end * 0.35) & (src.index < t_end * 0.65)] == "gopro"
    ).all()
    assert (src[src.index > t_end * 0.75] == "watch").all()
    # Ten GoPro points a second where filmed.
    filmed = fused[fused["source"] == "gopro"]
    assert len(filmed) / (filmed["t"].iloc[-1] - filmed["t"].iloc[0]) == pytest.approx(
        10, rel=0.05
    )
    assert gopro_share(fused, t_end * 0.4, t_end * 0.6) > 0.95
    assert gopro_share(fused, 0, t_end * 0.2) == 0


def test_bad_camera_fixes_are_skipped(tmp_path):
    watch = ride_at(START, laps=3)
    cam = watch.copy()
    cam.loc[cam.index[50:60], "lat"] += 0.001  # a ~110 m GPS jump for 10 s
    write_gopro_mp4(tmp_path / "v.mp4", START, cam)
    video = read_video(tmp_path / "v.mp4")
    fused = fuse(watch, [(video, 0.0)])
    worst = np.abs(
        fused["lat"].to_numpy()
        - np.interp(
            (fused["time"] - watch["time"].iloc[0]).dt.total_seconds(),
            watch["t"],
            watch["lat"],
        )
    ).max()
    assert worst * 111_320 < 25


def test_no_videos_means_the_watch_track_unchanged():
    watch = ride_at(START, laps=3)
    out = fuse(watch, [])
    assert (out["source"] == "watch").all() and len(out) == len(watch)


def test_saved_summary_says_which_gps(tmp_path):
    watch = ride_at(START, laps=4)
    write_gopro_mp4(tmp_path / "v.mp4", START, watch)
    video = read_video(tmp_path / "v.mp4")
    fused = add_metrics(fuse(watch, [(video, 0.0)]))
    s = Settings(gate_idx=50)
    assert ride_summary(watch, analyse(watch, s, None))["gps_source"] == "watch"
    assert ride_summary(fused, analyse(fused, s, None))["gps_source"] == "gopro+watch"


# ------------------------------------------------------------------ jump types
@pytest.mark.parametrize(
    ("landing_dh", "face", "drop_after", "air", "expect"),
    [
        (0.9, 3.4, 0.6, 0.83, "Step-up"),
        (-1.0, 0.7, 1.8, 0.61, "Step-down"),
        (-0.46, 0.7, 3.8, 0.36, "Step-down"),  # lands onto a downhill
        (-0.34, 0.1, 2.4, 0.29, "Roller / crest"),  # no face, short float
        (-0.2, 2.1, 1.9, 0.52, "Tabletop"),  # level landing: tabletop or double
        (0.25, 4.3, 0.6, 0.73, "Tabletop"),
    ],
)
def test_jump_type_suggestions(landing_dh, face, drop_after, air, expect):
    from gps_lap_timer.airtime import suggest_type

    shape = {
        "landing_dh_m": landing_dh,
        "face_m": face,
        "drop_after_m": drop_after,
        "flight_m": 8.0,
    }
    kind, why = suggest_type(shape, air)
    assert kind == expect and why
    assert suggest_type({}, 0.5)[0] == "Not sure"


def test_jump_shape_sees_a_step_up():
    """A straight run: flat, a 2 m face up to the lip, a 9 m flight, landing on a
    plateau 1 m higher than the lip. Measured from the camera's GPS height."""
    from gps_lap_timer.airtime import jump_shape, suggest_type
    from gps_lap_timer.gopro import VideoInfo

    speed = 12.0  # m/s
    t = np.arange(0, 20, 0.1)
    d = speed * t
    lip = 120.0  # metres along the run
    # Flat, then a 2 m face up to the lip; under the flight the ground stays at
    # lip height, and from 8 m on it's a plateau 1 m above the lip.
    ground = np.select(
        [d < lip - 10, d <= lip, d < lip + 8],
        [0.0, (d - (lip - 10)) * 0.2, 2.0],
        default=3.0,
    )
    cos0 = math.cos(math.radians(41.0))
    gps = pd.DataFrame(
        {
            "video_t": t,
            "utc": pd.Timestamp("2026-11-15T20:00:00Z") + pd.to_timedelta(t, unit="s"),
            "lat": 41.0 + 0 * d,
            "lon": -92.0 + np.degrees(d / (6_371_000 * cos0)),
            "alt_m": 230 + ground,
            "speed_ms": speed,
        }
    )
    video = VideoInfo(Path("x"), 20.0, None, True, gps)
    takeoff_t = lip / speed
    runs = pd.DataFrame({"video_t": [takeoff_t] * 3, "air_s": [0.75] * 3})
    shape = jump_shape(video, runs)
    assert shape["flight_m"] == pytest.approx(9.0, abs=0.5)
    assert shape["face_m"] == pytest.approx(2.0, abs=0.3)
    assert shape["landing_dh_m"] == pytest.approx(1.0, abs=0.2)
    assert suggest_type(shape, 0.75)[0] == "Step-up"


# ------------------------------------------------------------------ airtime
def test_airtime_measured_from_the_accelerometer(tmp_path):
    ride = ride_at(START, laps=4)
    lap_s = 60.0  # rounded_square laps are ~60 s at this pace
    write_gopro_mp4(
        tmp_path / "v.mp4", START, ride, accel=jumps_at([20.0, 45.0], lap_s, air_s=0.6)
    )
    video = read_video(tmp_path / "v.mp4")
    assert len(video.accel) == pytest.approx(200 * int(ride["t"].iloc[-1]), rel=0.01)
    airs = find_airtime(video)
    assert len(airs) >= 6  # two jumps per lap over ~4 laps
    assert airs["air_s"].median() == pytest.approx(0.6, abs=0.06)
    assert airs["landing_g"].median() == pytest.approx(4.0, abs=0.5)


def test_short_dips_and_standing_still_are_not_jumps(tmp_path):
    ride = ride_at(START, laps=3)
    stopped = ride.assign(speed_kmh=0.0)

    def bumps(t):
        g = np.ones_like(t)
        g[np.mod(t, 10) < 0.1] = 0.05  # 0.1 s dips: whoops, not jumps
        return g

    write_gopro_mp4(tmp_path / "bumps.mp4", START, ride, accel=bumps)
    assert find_airtime(read_video(tmp_path / "bumps.mp4")).empty
    write_gopro_mp4(
        tmp_path / "dropped.mp4", START, stopped, accel=jumps_at([5.0], 30.0, 0.6)
    )
    assert find_airtime(read_video(tmp_path / "dropped.mp4")).empty  # not riding


def test_jumps_grouped_by_where_they_are_on_the_lap(tmp_path):
    ride = ride_at(START, laps=5)
    laps, _clean = timed(ride)
    lap_s = float(laps["time_s"].median())
    first = float(laps["start_s"].iloc[0])
    # Two jumps at fixed spots on the lap; times measured from the first lap start.
    accel = jumps_at([first % lap_s + 10.0, first % lap_s + 35.0], lap_s, air_s=0.5)
    write_gopro_mp4(tmp_path / "v.mp4", START, ride, accel=accel)
    video = read_video(tmp_path / "v.mp4")
    placed = place_jumps(find_airtime(video), video, ride, 0.0, laps)
    jumps, per_lap = group_jumps(placed, len(laps))
    assert len(jumps) == 2
    assert list(jumps["jump"]) == [1, 2]
    assert (jumps["times"] == len(laps)).all()  # each jumped on every lap
    assert jumps["lap_dist"].iloc[0] < jumps["lap_dist"].iloc[1]
    assert per_lap.groupby("lap")["jump"].nunique().eq(2).all()
    assert isinstance(per_lap, pd.DataFrame)
