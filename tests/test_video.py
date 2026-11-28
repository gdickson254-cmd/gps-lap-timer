"""GoPro telemetry reading, video/ride sync, the synced player and the video server.

The MP4s here are built in the test: a tiny file with just a GPMF telemetry
track, laid out the way GoPro cameras write it (no real footage needed).
"""

import math
import struct
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from test_corners import R, rounded_square, timed

from gps_lap_timer.corners import corner_times, find_corners
from gps_lap_timer.gopro import (
    align,
    find_videos,
    overlap_s,
    read_video,
    ride_to_video,
    video_to_ride,
)
from gps_lap_timer.units import US
from gps_lap_timer.videoplayer import build_timeline, player_html
from gps_lap_timer.videoserve import VideoServer

SCALE = [10_000_000, 10_000_000, 1000, 1000, 100]  # GoPro's GPS5 scaling


# ------------------------------------------------------------------ fake GoPro MP4
def klv(key: bytes, typ: bytes, ssize: int, repeat: int, data: bytes) -> bytes:
    pad = (-len(data)) % 4
    return struct.pack(">4scBH", key, typ, ssize, repeat) + data + b"\0" * pad


def nest(key: bytes, *children: bytes) -> bytes:
    body = b"".join(children)
    return struct.pack(">4scBH", key, b"\0", 4, len(body) // 4) + body


ACCL_SCALE = 418  # counts per m/s², as GoPro writes it


def gpmf_sample(
    utc: datetime,
    rows: list[tuple[float, float, float, float]],
    accel_g: np.ndarray | None = None,
) -> bytes:
    """One second of GPMF: GPS5 fixes, and optionally an ACCL stream (total g per
    reading, written as straight down so the camera's orientation doesn't matter)."""
    gps5 = b"".join(
        struct.pack(
            ">5i", *(round(v * s) for v, s in zip((*r, r[3]), SCALE, strict=True))
        )
        for r in rows
    )
    stamp = utc.strftime("%y%m%d%H%M%S") + f".{utc.microsecond // 1000:03d}"
    streams = [
        nest(
            b"STRM",
            klv(b"SCAL", b"l", 4, 5, struct.pack(">5i", *SCALE)),
            klv(b"GPSU", b"U", 16, 1, stamp.encode()),
            klv(b"GPS5", b"l", 20, len(rows), gps5),
        )
    ]
    if accel_g is not None:
        counts = b"".join(
            struct.pack(">3h", 0, 0, round(g * 9.80665 * ACCL_SCALE)) for g in accel_g
        )
        streams.append(
            nest(
                b"STRM",
                klv(b"SCAL", b"s", 2, 1, struct.pack(">h", ACCL_SCALE)),
                klv(b"ACCL", b"s", 6, len(accel_g), counts),
            )
        )
    return nest(b"DEVC", *streams)


def box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def full(kind: bytes, payload: bytes) -> bytes:
    return box(kind, b"\0\0\0\0" + payload)


def write_gopro_mp4(
    path,
    start_utc: datetime,
    track: pd.DataFrame,
    per_s: int = 10,
    accel=None,
    accel_hz: int = 200,
):
    """An MP4 with one 'gpmd' track: one GPMF sample per second, `per_s` fixes each.

    `accel(t_seconds_array) -> total g` adds an accelerometer stream at `accel_hz`.
    """
    samples = []
    seconds = int(track["t"].iloc[-1])
    t = track["t"].to_numpy()
    for s in range(seconds):
        sub = np.linspace(s, s + 1, per_s, endpoint=False)
        rows = [
            (
                float(np.interp(x, t, track["lat"])),
                float(np.interp(x, t, track["lon"])),
                230.0,
                float(np.interp(x, t, track["speed_kmh"])) / 3.6,
            )
            for x in sub
        ]
        g = None
        if accel is not None:
            g = accel(np.linspace(s, s + 1, accel_hz, endpoint=False))
        samples.append(gpmf_sample(start_utc + timedelta(seconds=s), rows, g))
    ftyp = box(b"ftyp", b"mp41\0\0\0\0mp41")
    mdat_payload = b"".join(samples)
    mdat_start = len(ftyp) + 8
    offsets, pos = [], mdat_start
    for smp in samples:
        offsets.append(pos)
        pos += len(smp)
    timescale = 1000
    stbl = box(
        b"stbl",
        full(b"stsd", struct.pack(">I", 1) + box(b"gpmd", b"\0" * 8))
        + full(b"stts", struct.pack(">III", 1, len(samples), 1000))
        + full(b"stsc", struct.pack(">IIII", 1, 1, 1, 1))
        + full(
            b"stsz",
            struct.pack(f">II{len(samples)}I", 0, len(samples), *map(len, samples)),
        )
        + full(b"stco", struct.pack(f">I{len(samples)}I", len(samples), *offsets)),
    )
    mdia = box(
        b"mdia",
        full(
            b"mdhd",
            struct.pack(">IIII", 0, 0, timescale, len(samples) * 1000) + b"\0" * 4,
        )
        + full(b"hdlr", b"\0\0\0\0meta" + b"\0" * 12 + b"GoPro MET\0")
        + box(b"minf", stbl),
    )
    created = int((start_utc - datetime(1904, 1, 1, tzinfo=UTC)).total_seconds())
    moov = box(
        b"moov",
        full(
            b"mvhd",
            struct.pack(">IIII", created, created, 1000, len(samples) * 1000)
            + b"\0" * 80,
        )
        + box(b"trak", mdia),
    )
    path.write_bytes(ftyp + box(b"mdat", mdat_payload) + moov)


def ride_at(start_utc: datetime, laps: int = 4) -> pd.DataFrame:
    df = rounded_square(laps=laps)
    shift = start_utc - df["time"].iloc[0].to_pydatetime()
    return df.assign(time=df["time"] + shift)


# ------------------------------------------------------------------ reading
def test_reads_gps_and_clock_from_a_gopro_mp4(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    write_gopro_mp4(tmp_path / "GX010001.MP4", start, ride)
    v = read_video(tmp_path / "GX010001.MP4")
    assert v.has_gps
    assert v.duration_s == pytest.approx(int(ride["t"].iloc[-1]), abs=1)
    assert v.gps["utc"].iloc[0] == pd.Timestamp(start)
    assert len(v.gps) == 10 * int(ride["t"].iloc[-1])  # 10 fixes per second
    assert v.gps["lat"].iloc[0] == pytest.approx(ride["lat"].iloc[0], abs=1e-6)
    assert v.gps["video_t"].diff().dropna().max() <= 0.11


def test_file_without_telemetry_or_not_mp4(tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_bytes(b"hello, not a video")
    with pytest.raises(ValueError, match="Not an MP4"):
        read_video(bad)
    assert find_videos([tmp_path]) == [bad]
    assert find_videos([tmp_path / "missing"]) == []


def test_telemetry_file_keeps_a_clip_in_sync(tmp_path):
    from gps_lap_timer.gopro import load_telemetry, save_telemetry

    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    write_gopro_mp4(tmp_path / "v.mp4", start, ride, accel=lambda t: np.ones_like(t))
    full = read_video(tmp_path / "v.mp4")
    # A clip from 30 s to 90 s of the original.
    save_telemetry(full, tmp_path / "clip.json.gz", 30.0, 90.0)
    clip = load_telemetry(
        tmp_path / "clip.json.gz", url="https://x/clip.mp4", title="T"
    )
    assert clip.url == "https://x/clip.mp4" and clip.title == "T"
    assert clip.duration_s == pytest.approx(60.0)
    assert clip.gps["video_t"].min() == pytest.approx(0.0, abs=0.11)
    assert clip.gps["video_t"].max() <= 60.0
    # The same moment (UTC) is at video time t in the original and t-30 in the clip.
    moment = full.gps.iloc[500]
    in_clip = clip.gps[clip.gps["utc"] == moment["utc"]].iloc[0]
    assert in_clip["video_t"] == pytest.approx(moment["video_t"] - 30.0, abs=1e-3)
    assert in_clip["lat"] == pytest.approx(moment["lat"], abs=1e-6)
    assert len(clip.accel) == pytest.approx(60 * 200, rel=0.02)
    # Ride time -> clip time is 30 s earlier than -> original time (60 s is inside
    # the clip); a moment outside the clip has no clip time.
    assert np.isnan(ride_to_video(np.array([100.0]), clip, ride, 0.0)[0])
    t = np.array([60.0])
    assert ride_to_video(t, clip, ride, 0.0)[0] == pytest.approx(
        ride_to_video(t, full, ride, 0.0)[0] - 30.0, abs=0.05
    )


# ------------------------------------------------------------------ syncing
def test_video_matches_its_ride_and_the_watch_lag_is_found(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    # The camera's GPS is 1.5 s ahead of the watch's (the watch smooths its fixes).
    cam = ride.assign(t=ride["t"] - 1.5)
    cam = cam[cam["t"] >= 0]
    write_gopro_mp4(tmp_path / "v.mp4", start, cam)
    v = read_video(tmp_path / "v.mp4")
    assert overlap_s(v, ride) > 100
    lag, spread = align(v, ride)
    assert lag == pytest.approx(1.5, abs=0.15)
    assert spread < 2
    # Round trip: ride time -> video time -> ride time.
    t = np.array([20.0, 60.0, 100.0])
    assert video_to_ride(ride_to_video(t, v, ride, lag), v, ride, lag) == pytest.approx(
        t, abs=0.05
    )

    other_day = ride_at(start + timedelta(days=1))
    assert overlap_s(v, other_day) == 0


def test_another_riders_camera_is_far_from_the_watch(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    # Same time, but 60 m away (a friend on another part of the track).
    friend = ride.assign(lat=ride["lat"] + 60 / R * 180 / math.pi)
    write_gopro_mp4(tmp_path / "friend.mp4", start, friend)
    _, spread = align(read_video(tmp_path / "friend.mp4"), ride)
    assert spread > 40


# ------------------------------------------------------------------ player
def test_timeline_puts_laps_and_corners_at_the_right_video_times(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    write_gopro_mp4(tmp_path / "v.mp4", start, ride)
    v = read_video(tmp_path / "v.mp4")
    laps, clean = timed(ride)
    corners = find_corners(ride, clean.iloc[0])
    runs = corner_times(ride, clean, corners)
    tl = build_timeline(ride, laps, runs, corners, v, 0.0, US)
    assert [c["lap"] for c in tl["chapters"]] == laps["lap"].tolist()
    first = tl["chapters"][0]
    assert first["t"] == pytest.approx(laps["start_s"].iloc[0], abs=0.2)  # no lag here
    assert len(first["corners"]) == len(corners)
    # A corner button starts 2 s before that corner's entry line.
    entry = runs[(runs["lap"] == first["lap"]) & (runs["corner"] == 1)]["entry_t"].iloc[
        0
    ]
    assert first["corners"][0]["t"] == pytest.approx(entry - 2, abs=0.2)
    # Mid-lap the overlay shows the lap number and a sensible speed (mph).
    i = int((laps["start_s"].iloc[0] + 5) / tl["step"])
    assert tl["lap"][i] == first["lap"]
    assert 5 < tl["speed"][i] < 40
    page = player_html("http://127.0.0.1:1/v/x", tl)
    assert "<video" in page and "requestAnimationFrame" in page
    assert all(h is None for h in tl["hr"]) and tl["hrPeak"] is None  # no HR here


def test_heart_rate_follows_the_video(tmp_path):
    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    # Heart rate climbing steadily through the ride: 100 bpm + 0.2 bpm a second.
    ride = ride.assign(heart_rate=100 + 0.2 * ride["t"])
    write_gopro_mp4(tmp_path / "v.mp4", start, ride)
    v = read_video(tmp_path / "v.mp4")
    laps, _ = timed(ride)
    tl = build_timeline(ride, laps, pd.DataFrame(), [], v, 0.0, US)
    i = int(60 / tl["step"])  # one minute into the video = one minute into the ride
    assert tl["hr"][i] == pytest.approx(112, abs=1)
    assert tl["hrPeak"] == pytest.approx(ride["heart_rate"].max())
    page = player_html("http://127.0.0.1:1/v/x", tl)
    assert 'id="hr"' in page and "bpm" in page


# ------------------------------------------------------------------ server
def test_video_server_streams_registered_files_only(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(bytes(range(256)) * 1000)  # 256 kB
    secret = tmp_path / "secret.txt"
    secret.write_text("private")
    srv = VideoServer()
    url = srv.url_for(clip)
    assert url.startswith("http://127.0.0.1:")

    whole = urllib.request.urlopen(url, timeout=5)
    assert whole.status == 200 and len(whole.read()) == 256_000

    req = urllib.request.Request(url, headers={"Range": "bytes=1000-1999"})
    part = urllib.request.urlopen(req, timeout=5)
    assert part.status == 206
    assert part.headers["Content-Range"] == "bytes 1000-1999/256000"
    assert part.read() == (bytes(range(256)) * 1000)[1000:2000]

    base = url.rsplit("/v/", 1)[0]
    for probe in ("/v/not-a-token", "/v/../secret.txt", f"/{secret}", "/"):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + probe, timeout=5)
        assert err.value.code == 404
