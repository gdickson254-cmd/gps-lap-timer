"""Database storage.

Pure tests always run. Tests that touch PostgreSQL run only against the test
database (LAP_TIMER_TEST_DATABASE_URL, written by `gps-lap-timer-db-setup`),
whose name must end in `_test`; they're skipped if it isn't set up.
"""

from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest
from test_corners import rounded_square

from gps_lap_timer import db
from gps_lap_timer.analysis import Settings, analyse, none_if_nan, settings_for
from gps_lap_timer.tracks import line_at


# ------------------------------------------------------------------ pure
def test_garmin_id_from_file_name():
    assert db.garmin_id("2026-11-15_running_County_12345678901.zip") == 12345678901
    assert db.garmin_id("my ride.gpx") is None


def test_nan_becomes_null():
    assert none_if_nan(np.nan) is None
    assert (
        none_if_nan(np.float64(1.5)) == 1.5
        and type(none_if_nan(np.float64(1.5))) is float
    )
    assert type(none_if_nan(np.int64(3))) is int
    assert none_if_nan("clean") == "clean"


def test_describe_never_shows_the_password():
    url = "postgresql://lap_timer:s3cr3t-pass@localhost:5432/lap_timer"
    assert db.describe(url) == "lap_timer on localhost:5432"
    assert "s3cr3t" not in db.describe(url)


def test_write_env_keeps_other_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("GARMIN_EMAIL=x\nLAP_TIMER_DATABASE_URL=old\n")
    monkeypatch.setattr(db, "ENV_FILE", env)
    db._write_env({"LAP_TIMER_DATABASE_URL": "new", "LAP_TIMER_TEST_DATABASE_URL": "t"})
    lines = env.read_text().splitlines()
    assert "GARMIN_EMAIL=x" in lines
    assert (
        "LAP_TIMER_DATABASE_URL=new" in lines
        and "LAP_TIMER_DATABASE_URL=old" not in lines
    )
    assert "LAP_TIMER_TEST_DATABASE_URL=t" in lines


def test_settings_use_the_saved_track_or_fall_back_to_auto():
    df = rounded_square(laps=4)
    track = {
        "name": "Square",
        "start": line_at(df, 5),
        "width_m": 25,
        "holeshot": line_at(df, 30),
    }
    s = settings_for(df, track)
    assert s.track_name == "Square" and s.width_m == 25
    assert s.holeshot is not None and s.sec_start is None
    auto = settings_for(df, None)
    assert auto.track_name is None and auto.gate_idx is not None


def test_analyse_matches_a_direct_lap_count():
    df = rounded_square(laps=4)
    r = analyse(df, Settings(gate_idx=5), total_kcal=100)
    assert len(r.laps) == 3 and len(r.clean) == 3
    assert len(r.corners) == 4
    assert r.splits is not None and r.splits.shape == (3, 9)
    assert r.body["kcal"].sum() <= 100
    assert set(r.lines) == {"start"}


# ------------------------------------------------------------------ PostgreSQL
@pytest.fixture
def test_db():
    url = db.database_url(db.TEST_URL_VAR)
    if not url:
        pytest.skip("Test database not set up (run: uv run gps-lap-timer-db-setup)")
    name = urlsplit(url).path.lstrip("/")
    # Safety: only ever empty a database that is clearly the test one.
    assert name.endswith("_test"), f"refusing to use non-test database {name!r}"
    with db.connect(url) as conn:
        assert conn.execute("SELECT current_database()").fetchone()[0] == name
        db.ensure_schema(conn)
        with conn.transaction():
            conn.execute("TRUNCATE rides CASCADE")
        yield conn


def save(conn, ride_id, df, s, food=None):
    db.save_ride(
        conn,
        ride_id=ride_id,
        file_name=f"2026-11-15_running_Test_{ride_id}.zip",
        activity_date=pd.Timestamp("2026-11-15").date(),
        df=df,
        result=analyse(df, s, 120),
        food=food,
    )


def test_ride_is_saved_with_all_its_rows(test_db):
    df = rounded_square(laps=4)
    save(
        test_db, "1234567", df, Settings(gate_idx=5, holeshot=30), {"food_kcal": 900.0}
    )
    counts = db.ride_counts(test_db)
    assert counts["rides"] == 1 and counts["laps"] == 3
    assert counts["corner_runs"] == 3 * 4
    row = test_db.execute(
        "SELECT garmin_activity_id, laps, clean_laps, best_lap_s, ideal_lap_s, food_kcal,"
        " lines->'start' ? 'heading_deg' FROM rides"
    ).fetchone()
    assert row[0] == 1234567 and row[1] == 3 and row[2] == 3
    assert row[3] > 0 and row[4] <= row[3] + 1e-6 and row[5] == 900.0 and row[6]
    segs = test_db.execute("SELECT count(*) FROM segment_times").fetchone()[0]
    assert segs == 3 * 9
    hist = test_db.execute("SELECT count(*) FROM lap_history").fetchone()[0]
    assert hist == 3


def test_saving_again_replaces_instead_of_duplicating(test_db):
    df = rounded_square(laps=4)
    save(test_db, "r1", df, Settings(gate_idx=5))
    save(test_db, "r1", df, Settings(gate_idx=5, width_m=30))
    assert db.ride_counts(test_db)["rides"] == 1
    assert db.ride_counts(test_db)["laps"] == 3
    width = test_db.execute("SELECT line_width_m FROM rides").fetchone()[0]
    assert width == 30


def test_failed_save_leaves_previous_rows_intact(test_db, monkeypatch):
    df = rounded_square(laps=4)
    save(test_db, "r2", df, Settings(gate_idx=5))

    def broken(*_a, **_k):
        raise RuntimeError("boom")

    # Fail part-way through (after the old rows were deleted): the transaction
    # must roll back, so the earlier save is still there.
    monkeypatch.setattr(db, "_rows", broken)
    with pytest.raises(RuntimeError):
        save(test_db, "r2", df, Settings(gate_idx=5, width_m=40))
    assert db.ride_counts(test_db)["rides"] == 1
    assert test_db.execute("SELECT line_width_m FROM rides").fetchone()[0] == 20
