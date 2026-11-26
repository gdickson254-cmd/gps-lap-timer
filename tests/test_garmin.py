import pytest

from gps_lap_timer.garmin import download_all, fetch_recent, filename_for, with_gps


def act(aid, kind="walking", gps=True, name="Morning Walk"):
    return {
        "activityId": aid,
        "startTimeLocal": "2026-11-15 15:13:54",
        "activityType": {"typeKey": kind},
        "activityName": name,
        "hasPolyline": gps,
    }


def test_filename_is_safe_and_ends_with_id():
    name = filename_for(act(42, name='Walk: "park" / loop'))
    assert name == "2026-11-15_walking_Walk-park-loop_42.zip"


def test_with_gps_drops_indoor_and_filters_type():
    acts = [act(1), act(2, gps=False), act(3, kind="running")]
    assert [a["activityId"] for a in with_gps(acts, None)] == [1, 3]
    assert [a["activityId"] for a in with_gps(acts, {"running"})] == [3]


def test_download_skips_existing_and_never_overwrites(tmp_path):
    (tmp_path / "old_name_1.zip").write_bytes(b"original")
    calls = []

    def fake_download(aid):
        calls.append(aid)
        return b"new-" + aid.encode()

    saved = download_all(
        [act(1), act(2)], tmp_path, fake_download, pause_s=0, log=lambda _: None
    )
    assert calls == ["2"]  # 1 was already there
    assert [p.name for p in saved] == ["2026-11-15_walking_Morning-Walk_2.zip"]
    assert (tmp_path / "old_name_1.zip").read_bytes() == b"original"


def test_fetch_recent_downloads_only_new_gps_rides(tmp_path, monkeypatch):
    class FakeApi:
        def get_activities_by_date(self, start, end):
            return [act(1), act(2, gps=False), act(3, kind="running")]

        def download_activity(self, aid, fmt):
            return f"file {aid}".encode()

    monkeypatch.setattr("gps_lap_timer.garmin.connect", lambda _t: FakeApi())
    monkeypatch.setattr("gps_lap_timer.garmin.time.sleep", lambda _s: None)
    (tmp_path / "old_1.zip").write_bytes(b"already here")
    saved = fetch_recent(tmp_path, days=7)
    assert [p.name for p in saved] == ["2026-11-15_running_Morning-Walk_3.zip"]
    assert (tmp_path / "old_1.zip").read_bytes() == b"already here"


def test_download_refuses_to_overwrite_a_clashing_file(tmp_path, monkeypatch):
    target = tmp_path / "2026-11-15_walking_Morning-Walk_3.zip"
    target.write_bytes(b"keep")
    # Defeat the id-based skip so the write itself is reached.
    monkeypatch.setattr("gps_lap_timer.garmin.already_downloaded", lambda *_: False)
    with pytest.raises(FileExistsError):
        download_all([act(3)], tmp_path, lambda _: b"x", pause_s=0, log=lambda _: None)
    assert target.read_bytes() == b"keep"
