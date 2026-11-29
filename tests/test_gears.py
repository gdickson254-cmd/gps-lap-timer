"""Gear from engine sound: engine speed from synthetic two-stroke audio, then
the gear from speed / rpm against the bike's gear table."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from test_corners import timed
from test_video import ride_at, write_gopro_mp4

from gps_lap_timer import gears
from gps_lap_timer.gears import Bike, engine_speed, gear_of_ratio, gear_track
from gps_lap_timer.gopro import load_telemetry, read_video, save_telemetry
from gps_lap_timer.units import US
from gps_lap_timer.videoplayer import build_timeline, player_html

SR = gears.SAMPLE_RATE
BIKE = Bike(name="Test 2T", strokes=2, gears={2: 9.15, 3: 11.0})


def engine_audio(rpm_at, seconds, harmonics=(1.0, 0.8, 0.6, 1.2, 1.0, 0.5, 0.4, 0.3)):
    """A two-stroke's sound: harmonics of the firing rate (rpm / 60), in noise."""
    t = np.arange(int(seconds * SR)) / SR
    f0 = rpm_at(t) / 60.0
    phase = 2 * np.pi * np.cumsum(f0) / SR
    rng = np.random.default_rng(1)
    x = sum(a * np.sin((k + 1) * phase) for k, a in enumerate(harmonics))
    return (3000 * x + 4000 * rng.standard_normal(len(t))).astype(np.float32)


def test_engine_speed_follows_revs_and_a_shift():
    # Revs climb 4000 -> 6000 over 8 s, the shift drops them 17 %, then climb again.
    def rpm_at(t):
        return np.where(t < 8, 4000 + 250 * t, 6000 / 1.2 + 200 * (t - 8))

    eng = engine_speed(engine_audio(rpm_at, 14), bike=BIKE)
    truth = rpm_at(eng["video_t"].to_numpy())
    err = np.abs(eng["rpm"] / truth - 1)
    away_from_shift = np.abs(eng["video_t"] - 8) > 0.75
    assert (err[away_from_shift] < 0.03).mean() > 0.95
    assert eng["strength"].median() > gears.MIN_STRENGTH


def test_engine_speed_is_not_fooled_into_half_the_revs():
    # Fundamental almost silent, strong even harmonics: half the true rate shares
    # every other harmonic, so a naive tracker reads half the rpm.
    def rpm_at(t):
        return np.full_like(t, 7200.0)

    weak_fundamental = (0.05, 1.2, 0.3, 1.0, 0.3, 0.8, 0.2, 0.5)
    eng = engine_speed(engine_audio(rpm_at, 6, weak_fundamental), bike=BIKE)
    assert eng["rpm"].median() == pytest.approx(7200, rel=0.03)


def test_ratio_to_gear():
    g = gear_of_ratio(np.array([9.15, 9.6, 11.0, 10.4, 10.05, 13.0, np.nan]), BIKE)
    assert g.tolist() == [2, 2, 3, 3, 0, 0, 0]  # halfway or far off: unknown


def gps_at(kmh_at, seconds):
    t = np.arange(0, seconds, 0.1)
    return pd.DataFrame({"video_t": t, "speed_ms": kmh_at(t) / 3.6})


def engine_from(rpm, seconds, strength=6.0):
    t = np.arange(0.5, seconds, gears.HOP_S)
    return pd.DataFrame({"video_t": t, "rpm": rpm(t), "strength": strength})


def test_gear_track_reads_gears_and_blanks_what_it_cant_know():
    # 2nd gear for 10 s, then 3rd; slow at the end; a jump at 14 s.
    def rpm(t):
        return np.full_like(t, 5000.0)

    def kmh(t):
        return np.where(t < 10, 5 * 9.15, np.where(t < 18, 5 * 11.0, 8.0))

    airs = pd.DataFrame({"video_t": [14.0], "air_s": [0.8]})
    g = gear_track(engine_from(rpm, 20), gps_at(kmh, 20), airs, BIKE)
    at = g.set_index("video_t")["gear"]
    assert at[5.0] == 2 and at[12.0] == 3 and at[17.0] == 3
    assert at[19.5] == 0  # too slow to tell
    # In the air the reading is meaningless, but the gear either side is the
    # same, so the short gap is bridged.
    assert at[14.25] == 3


def test_gear_track_ignores_flickers_and_weak_readings():
    def rpm(t):
        return np.full_like(t, 5000.0)

    def kmh(t):
        # 2nd, with a single 0.25 s blip that looks like 3rd
        return np.where(np.abs(t - 5.0) < 0.1, 5 * 11.0, 5 * 9.15)

    g = gear_track(engine_from(rpm, 10), gps_at(kmh, 10), None, BIKE)
    assert set(g["gear"]) == {2}
    weak = gear_track(engine_from(rpm, 10, strength=1.0), gps_at(kmh, 10), None, BIKE)
    assert set(weak["gear"]) == {0}


def test_engine_speed_travels_with_a_demo_clip_and_shows_on_the_video(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    write_gopro_mp4(tmp_path / "v.mp4", start, ride)
    full = read_video(tmp_path / "v.mp4")
    assert full.engine.empty  # not decoded until asked for
    full.engine = engine_from(lambda t: np.full_like(t, 4000.0), full.duration_s)
    save_telemetry(full, tmp_path / "clip.json.gz", 30.0, 90.0)
    clip = load_telemetry(tmp_path / "clip.json.gz")
    assert clip.engine["video_t"].min() == pytest.approx(0.0, abs=0.3)
    assert clip.engine["rpm"].eq(4000).all()

    laps, _ = timed(ride)
    seen = pd.DataFrame({"video_t": [10.0, 10.25, 10.5, 40.0], "gear": [3, 3, 3, 0]})
    tl = build_timeline(ride, laps, pd.DataFrame(), [], full, 0.0, US, gears=seen)
    step = tl["step"]
    assert tl["gear"][int(10.25 / step)] == 3
    assert tl["gear"][int(40.0 / step)] is None  # unknown there
    assert tl["gear"][int(60.0 / step)] is None  # no reading near
    page = player_html("http://127.0.0.1:1/v/x", tl)
    assert 'id="gear"' in page and "gear'" in page
    no_gears = build_timeline(ride, laps, pd.DataFrame(), [], full, 0.0, US)
    assert no_gears["gear"] is None


def test_old_telemetry_files_without_engine_still_load(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    write_gopro_mp4(tmp_path / "v.mp4", start, ride_at(start))
    save_telemetry(read_video(tmp_path / "v.mp4"), tmp_path / "t.json.gz")
    assert load_telemetry(tmp_path / "t.json.gz").engine.empty
