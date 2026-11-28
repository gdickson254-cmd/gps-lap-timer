import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from gps_lap_timer.demo import demo_gpx
from gps_lap_timer.views import VIEWS

APP = Path(__file__).parents[1] / "src" / "gps_lap_timer" / "app.py"


@pytest.fixture
def activities(tmp_path, monkeypatch):
    monkeypatch.setenv("GPS_LAP_TIMER_ACTIVITIES", str(tmp_path))
    # Never read or write the real track library or food data from tests.
    monkeypatch.setenv("GPS_LAP_TIMER_TRACKS", str(tmp_path / "tracks.json"))
    monkeypatch.setenv("GPS_LAP_TIMER_FOOD_DIR", str(tmp_path / "raw"))
    # Never save to the real database from tests (an empty value beats .env).
    monkeypatch.setenv("LAP_TIMER_DATABASE_URL", "")
    # Never scan the real Downloads/Videos folders for GoPro files.
    monkeypatch.setenv("GPS_LAP_TIMER_VIDEOS", str(tmp_path / "videos"))
    # No weather lookups from tests: an empty temporary cache, lookups off.
    monkeypatch.setenv("GPS_LAP_TIMER_WEATHER", "off")
    monkeypatch.setenv("GPS_LAP_TIMER_WEATHER_CACHE", str(tmp_path / "weather.json"))
    return tmp_path


def run_app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60).run()


def laps_shown(at: AppTest) -> int:
    return int(next(m for m in at.metric if m.label == "Laps").value)


def test_empty_folder_falls_back_to_demo(activities):
    at = run_app()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "Demo loop (generated)"
    assert laps_shown(at) >= 3


def test_lists_and_loads_files_from_the_activities_folder(activities):
    (activities / "walk.gpx").write_bytes(demo_gpx(laps=3))
    assert os.environ["GPS_LAP_TIMER_ACTIVITIES"] == str(activities)
    at = run_app()
    assert not at.exception
    assert at.sidebar.selectbox[0].value.startswith("walk.gpx")
    assert laps_shown(at) == 2


def slider(at: AppTest, label_start: str):
    return next(s for s in at.sidebar.slider if s.label.startswith(label_start))


def test_line_is_auto_placed_on_load(activities):
    at = run_app()
    assert slider(at, "Position").value > 0  # moved off the first GPS point
    assert laps_shown(at) >= 3


def test_us_units_are_the_default(activities):
    at = run_app()
    lap_columns = list(at.dataframe[0].value.columns)
    assert "Avg mph" in lap_columns and "Distance (ft)" in lap_columns
    assert any(c.value.split(" · ")[0].endswith(" mi") for c in at.caption)


def test_switching_to_metric(activities):
    at = run_app()
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[1]).run()
    assert not at.exception
    assert "Avg km/h" in list(at.dataframe[0].value.columns)


def buttons(at: AppTest, label: str):
    return next(b for b in at.segmented_control if b.label == label)


def show(at: AppTest, name: str) -> AppTest:
    """Press the Analysis button whose label contains `name`.

    (The test harness shows labels without their leading emoji, so match on the
    app's own labels.)"""
    buttons(at, "Analysis").set_value(next(v for v in VIEWS if name in v)).run()
    return at


def test_corner_analysis_and_coach_render(activities):
    at = show(run_app(), "Corners")
    assert not at.exception
    assert any(h.value == "Corner analysis" for h in at.subheader)
    assert any(e.label.endswith("Where you can improve") for e in at.expander)
    assert any("How sure is this?" in m.value for m in at.markdown)


def test_every_view_and_map_layer_renders(activities):
    at = run_app()
    assert not at.exception
    views = buttons(at, "Analysis")
    for want in (
        "Lap comparison",
        "Corners",
        "Line choice",
        "Heart rate",
        "Food",
        "Starts",
        "Elevation",
        "Track history",
    ):
        assert any(want in o for o in views.options), want
        show(at, want)
        assert not at.exception, want
    layer = buttons(at, "Map shows")
    for option in layer.options:
        layer.set_value(option).run()
        assert not at.exception, option
    # Pressing the selected view's button again keeps you on it.
    show(at, "Elevation")
    buttons(at, "Analysis").set_value(None).run()
    assert not at.exception
    assert any("barometric altitude" in c.value for c in at.caption)  # still Elevation


def test_activity_box_shows_duration_and_distance_separately(activities):
    at = run_app()
    box = next(m for m in at.metric if m.label == "Activity")
    assert "·" not in box.value and " mi" not in box.value  # short: no truncation
    assert any(c.value.split(" · ")[0].endswith(" mi") for c in at.caption)


def test_pinning_a_point_shows_every_lap_there(activities):
    at = run_app()
    at.session_state.pin_m = 150.0
    at.run()
    assert not at.exception
    assert any("Pinned at" in m.value for m in at.markdown)
    pinned = next(d for d in at.dataframe if "Time into lap" in d.value.columns)
    chosen = next(m for m in at.multiselect if m.label == "Laps to compare").value
    assert pinned.value["Lap"].tolist() == chosen  # one row per lap being compared
    next(b for b in at.button if b.label == "Clear pin").click().run()
    assert at.session_state.pin_m is None
    assert not any("Pinned at" in m.value for m in at.markdown)


def test_garmin_button_reports_a_missing_login(activities, monkeypatch):
    def no_login(_tokens):
        raise SystemExit(
            "No Garmin login tokens. Log in once with the garmin-connect project."
        )

    monkeypatch.setattr("gps_lap_timer.garmin.connect", no_login)
    at = run_app()
    next(b for b in at.sidebar.button if "Get new rides" in b.label).click().run()
    assert not at.exception
    assert any("No Garmin login tokens" in e.value for e in at.sidebar.error)


def test_food_view_reads_the_days_diary(activities):
    # Demo ride: 2026-11-01 09:00 UTC = 03:00 local at UTC-6.
    raw = activities / "raw"
    (raw / "mfp" / "diary").mkdir(parents=True)
    (raw / "garmin" / "summary").mkdir(parents=True)
    (raw / "garmin" / "summary" / "2026-11-01.json").write_text(
        '{"totalKilocalories": 3000, "wellnessStartTimeLocal": "2026-11-01T00:00:00.0",'
        ' "wellnessStartTimeGmt": "2026-11-01T06:00:00.0"}'
    )
    (raw / "mfp" / "diary" / "2026-11-01.json").write_text(
        '[{"type": "food_entry", "meal_name": "Breakfast", "meal_position": 0,'
        ' "food": {"brand_name": "", "description": "Oats"}, "servings": 1,'
        ' "created_at": "2026-11-01T07:30:00Z",'
        ' "nutritional_contents": {"energy": {"unit": "calories", "value": 300},'
        ' "carbohydrates": 54, "protein": 10, "fat": 5}}]'
    )
    at = show(run_app(), "Food")
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Logged").value == "300 kcal"
    assert next(m for m in at.metric if m.label == "Balance").value == "-2700 kcal"
    assert any("Oats" in str(d.value) for d in at.dataframe)


def test_food_view_without_data_explains(activities):
    at = show(run_app(), "Food")
    assert not at.exception
    assert any("Nothing logged" in i.value for i in at.info)


def test_saving_a_track_fills_track_history(activities):
    (activities / "2026-01-01_demo.gpx").write_bytes(demo_gpx(laps=4))
    at = run_app()
    at.sidebar.text_input[0].input("Demo MX").run()
    next(b for b in at.sidebar.button if "Save track" in b.label).click().run()
    assert not at.exception
    assert (activities / "tracks.json").exists()
    show(at, "Track history")
    assert any(m.label == "Sessions" for m in at.metric)
    # Re-opening the app recognises the track.
    at2 = run_app()
    assert any("Recognised" in c.value for c in at2.sidebar.caption)


def test_compare_days_overlays_laps_from_different_sessions(activities):
    (activities / "2026-01-01_demo.gpx").write_bytes(demo_gpx(laps=4, seed=1))
    (activities / "2026-01-08_demo.gpx").write_bytes(demo_gpx(laps=4, seed=2))
    at = show(run_app(), "Compare days")
    assert any("Save this track" in i.value for i in at.info)  # needs a saved track
    at.sidebar.text_input[0].input("Demo MX").run()
    next(b for b in at.sidebar.button if "Save track" in b.label).click().run()
    show(at, "Compare days")
    assert not at.exception
    assert any("2 sessions" in h.value for h in at.subheader)
    picker = next(
        m for m in at.multiselect if m.label.startswith("Laps to compare (any")
    )
    assert len(picker.value) >= 2  # this ride's best + the all-time / last session best
    summary = next(d for d in at.dataframe if "Session" in d.value.columns)
    assert set(summary.value["Session"]) == {"2026-01-01 #1", "2026-01-08 #1"}
    assert any("Biggest difference" in m.value for m in at.markdown)


def test_public_demo_hides_everything_personal(tmp_path, monkeypatch):
    """The shareable demo: sample rides only, nothing personal, nothing saved."""
    from gps_lap_timer.loader import load_gpx, to_ride_csv

    rides = tmp_path / "demo_rides"
    rides.mkdir()
    (rides / "2026-01-01_test-track_1.csv").write_text(
        to_ride_csv(load_gpx(demo_gpx(laps=4)))
    )
    monkeypatch.setenv("GPS_LAP_TIMER_DEMO", "1")
    monkeypatch.setenv("GPS_LAP_TIMER_ACTIVITIES", str(rides))
    monkeypatch.setenv("GPS_LAP_TIMER_TRACKS", str(tmp_path / "demo_tracks.json"))
    monkeypatch.setenv("GPS_LAP_TIMER_FOOD_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("LAP_TIMER_DATABASE_URL", "")
    at = run_app()
    assert not at.exception
    assert any("Demo" in i.value for i in at.info)
    labels = [b.label for b in at.sidebar.button]
    assert not any("Garmin" in lab or "Save" in lab for lab in labels)
    assert not at.sidebar.text_input  # no track naming / saving
    assert not any("Database" in m.value for m in at.sidebar.markdown)
    assert not any("Food" in o for o in buttons(at, "Analysis").options)
    assert at.sidebar.selectbox[0].value.startswith("2026-01-01_test-track_1.csv")
    assert not (tmp_path / "demo_tracks.json").exists()  # nothing written


def test_gopro_video_of_the_ride_is_used_and_jumps_found(activities):
    from datetime import UTC, datetime

    from test_gopro_data import jumps_at
    from test_video import ride_at, write_gopro_mp4

    from gps_lap_timer.loader import to_ride_csv

    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start, laps=5)
    (activities / "2026-11-15_test-ride.csv").write_text(
        to_ride_csv(ride[["time", "lat", "lon"]])
    )
    videos = activities / "videos"
    videos.mkdir()
    write_gopro_mp4(
        videos / "GX010001.MP4", start, ride, accel=jumps_at([15.0, 40.0], 60.0)
    )
    at = run_app()
    assert not at.exception
    toggle = next(t for t in at.sidebar.toggle if "GoPro" in t.label)
    assert toggle.value is True
    assert any("🎥 1 video" in c.value for c in at.caption)
    assert set(at.dataframe[0].value["GPS"]) == {"🎥 10 Hz"}
    show(at, "Jumps")
    assert not at.exception
    assert any("jumps on" in h.value for h in at.subheader)
    assert next(m for m in at.metric if m.label == "Biggest air").value.endswith("s")
    # Switching the GoPro data off goes back to the watch's track.
    toggle.set_value(False).run()
    assert not at.exception
    assert "GPS" not in at.dataframe[0].value.columns


def test_public_demo_streams_its_published_clip(tmp_path, monkeypatch):
    """Demo mode: the clip plays from its published URL, synced via its telemetry
    file, and the Jumps view works from that file's accelerometer data."""
    import json
    from datetime import UTC, datetime

    from test_gopro_data import jumps_at
    from test_video import ride_at, write_gopro_mp4

    from gps_lap_timer.gopro import read_video, save_telemetry
    from gps_lap_timer.loader import to_ride_csv

    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start, laps=5)
    rides = tmp_path / "demo_rides"
    rides.mkdir()
    (rides / "2026-11-15_test_1.csv").write_text(
        to_ride_csv(ride[["time", "lat", "lon"]])
    )
    write_gopro_mp4(tmp_path / "orig.mp4", start, ride, accel=jumps_at([15, 40], 60.0))
    vids = tmp_path / "demo_videos"
    vids.mkdir()
    save_telemetry(read_video(tmp_path / "orig.mp4"), vids / "clip.telemetry.json.gz")
    url = "https://example.invalid/releases/clip.mp4"
    (vids / "videos.json").write_text(
        json.dumps(
            [{"title": "Demo clip", "url": url, "telemetry": "clip.telemetry.json.gz"}]
        )
    )
    for k, v in {
        "GPS_LAP_TIMER_DEMO": "1",
        "GPS_LAP_TIMER_ACTIVITIES": str(rides),
        "GPS_LAP_TIMER_TRACKS": str(tmp_path / "tracks.json"),
        "GPS_LAP_TIMER_FOOD_DIR": str(tmp_path / "none"),
        "GPS_LAP_TIMER_DEMO_VIDEOS": str(vids / "videos.json"),
        "GPS_LAP_TIMER_VIDEOS": str(tmp_path / "no-local-videos"),
        "LAP_TIMER_DATABASE_URL": "",
    }.items():
        monkeypatch.setenv(k, v)
    at = run_app()
    assert not at.exception
    assert any("🎥 1 video" in c.value for c in at.caption)
    show(at, "Video")
    assert not at.exception
    assert not at.text_area  # no local folder settings in the demo
    page = next(iter(at.get("iframe"))).proto.srcdoc
    assert url in page and "127.0.0.1" not in page
    show(at, "Jumps")
    assert any("jumps on" in h.value for h in at.subheader)


def test_app_file_runs_directly_as_the_public_demo(tmp_path, monkeypatch):
    """Streamlit Cloud may be pointed at app.py instead of streamlit_app.py: in a
    public-style copy (demo rides, no activities folder) it must still load, and
    in demo mode. Runs a copy of the code in a fresh Python with no package
    installed, as the host would."""
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from gps_lap_timer.loader import load_gpx, to_ride_csv

    repo = Path(__file__).resolve().parents[1]
    copy = tmp_path / "public"
    shutil.copytree(repo / "src", copy / "src")
    (copy / "demo_rides").mkdir()
    (copy / "demo_rides" / "2026-01-01_t_1.csv").write_text(
        to_ride_csv(load_gpx(demo_gpx(laps=3)))
    )
    script = (
        "import sys\n"
        "from streamlit.testing.v1 import AppTest\n"
        "at = AppTest.from_file(sys.argv[1], default_timeout=120).run()\n"
        "import gps_lap_timer\n"
        "print(gps_lap_timer.__file__)\n"
        "print('EXC' if at.exception else 'OK', any('Demo' in i.value for i in at.info))\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GPS_LAP_TIMER", "LAP_TIMER", "PYTHONPATH"))
    }
    out = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            str(copy / "src" / "gps_lap_timer" / "app.py"),
        ],
        capture_output=True,
        check=False,  # the assertions below report the output if it failed
        text=True,
        cwd=copy,
        env=env,
        timeout=300,
    )
    lines = out.stdout.strip().splitlines()
    assert lines[-1] == "OK True", out.stdout + out.stderr
    # The code ran from the copied folder (as on the host), not this checkout.
    assert Path(lines[-2]).resolve().is_relative_to(copy.resolve()), lines[-2]


def test_demo_entry_reloads_modules_after_a_code_update(tmp_path):
    """The Streamlit Cloud failure: after an update, new app code met an old
    in-memory copy of a module (ImportError). The demo entry must notice the
    source changed and import the app's modules fresh."""
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    copy = tmp_path / "public"
    shutil.copytree(repo / "src", copy / "src")
    shutil.copy(repo / "streamlit_app.py", copy / "streamlit_app.py")
    (copy / "demo_rides").mkdir()
    views = copy / "src" / "gps_lap_timer" / "views.py"
    script = f"""
import sys, pathlib, os, time
from streamlit.testing.v1 import AppTest
entry = {str(copy / "streamlit_app.py")!r}
views = pathlib.Path({str(views)!r})
at = AppTest.from_file(entry, default_timeout=120).run()
print("first run ok:", not at.exception)
# Simulate the server being on the OLD code: views.py without a newer name...
import gps_lap_timer.views as v
del v.V_JUMPS
# ...then new code arriving on disk (any source change).
views.write_text(views.read_text(encoding="utf-8") + "\\n# updated\\n", encoding="utf-8")
os.utime(views, ns=(time.time_ns(), time.time_ns() + 10**9))
at = AppTest.from_file(entry, default_timeout=120).run()
print("after update ok:", not at.exception)
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GPS_LAP_TIMER", "LAP_TIMER", "PYTHONPATH"))
    }
    out = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        check=False,
        text=True,
        cwd=copy,
        env=env,
        timeout=300,
    )
    lines = out.stdout.strip().splitlines()
    assert "first run ok: True" in lines, out.stdout + out.stderr
    assert "after update ok: True" in lines, out.stdout + out.stderr


def test_track_profile_lists_corners_and_jumps_and_saves_your_calls(activities):
    import json
    from datetime import UTC, datetime

    from test_gopro_data import jumps_at
    from test_video import ride_at, write_gopro_mp4

    from gps_lap_timer.loader import to_ride_csv

    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start, laps=5)
    (activities / "2026-11-15_test-ride.csv").write_text(
        to_ride_csv(ride[["time", "lat", "lon"]])
    )
    (activities / "videos").mkdir()
    write_gopro_mp4(
        activities / "videos" / "GX010001.MP4",
        start,
        ride,
        accel=jumps_at([15.0, 40.0], 60.0),
    )
    at = show(run_app(), "Track profile")
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Corners").value == "4"
    assert int(next(m for m in at.metric if m.label == "Jumps").value) >= 1
    features = next(d for d in at.dataframe if "What" in d.value.columns).value
    kinds = " ".join(features["What"])
    assert "Corner" in kinds and "Jump" in kinds
    # In lap order.
    col = next(c for c in features.columns if c.startswith("Into lap"))
    assert features[col].is_monotonic_increasing
    # Without a saved track the types are shown but can't be saved.
    assert any("Save this track" in c.value for c in at.caption)

    # Save the track, then record your own call for the first jump.
    at.sidebar.text_input[0].input("Test MX").run()
    next(b for b in at.sidebar.button if "Save track" in b.label).click().run()
    show(at, "Track profile")
    assert any("Save jump types" in b.label for b in at.button)  # editable now
    saved = json.loads((activities / "tracks.json").read_text())["tracks"][0]
    assert "jump_types" not in saved
    next(b for b in at.button if "Save jump types" in b.label).click().run()
    saved = json.loads((activities / "tracks.json").read_text())["tracks"][0]
    assert saved["jump_types"] and all(t["type"] for t in saved["jump_types"])


def test_section_shows_passes(activities):
    at = run_app()
    at.session_state.sec_start = 100
    at.session_state.sec_end = 200
    at.run()
    assert not at.exception
    passes = int(next(m for m in at.metric if m.label == "Passes").value)
    assert passes >= 3  # demo loop: one pass per lap


def test_moving_the_line_and_auto_button_do_not_crash(activities):
    at = run_app()
    slider(at, "Position").set_value(400).run()
    assert not at.exception
    next(b for b in at.sidebar.button if "Auto-place" in b.label).click().run()
    assert not at.exception
    assert laps_shown(at) >= 3
