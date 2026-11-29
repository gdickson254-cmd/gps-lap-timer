"""Read the GPS track GoPro cameras record inside their MP4 files.

GoPro (HERO5 and later) stores telemetry as GPMF, a metadata track ("gpmd")
alongside the video: GPS position and speed many times a second, plus the GPS
satellite clock (UTC). That clock is what lets a video be matched to a Garmin
ride exactly, and the position puts every video frame on the track map.

Only the MP4's index and the small telemetry samples are read: never the video
itself, so even a multi-gigabyte file takes a moment. No ffmpeg needed.

Files exported or edited by an app or phone usually lose the telemetry track;
those are reported as having no GPS.
"""

from __future__ import annotations

import gzip
import json
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"dinf"}
MP4_EPOCH = datetime(1904, 1, 1, tzinfo=UTC)


@dataclass
class Track:
    handler: bytes = b""
    fmt: bytes = b""
    timescale: int = 0
    duration: int = 0
    sample_sizes: list[int] | None = None
    chunk_offsets: list[int] | None = None
    sample_to_chunk: list[tuple[int, int]] | None = (
        None  # (first chunk, samples per chunk)
    )
    sample_deltas: list[tuple[int, int]] | None = None  # (count, delta)


@dataclass
class VideoInfo:
    path: Path
    duration_s: float
    created_utc: datetime | None  # the camera's clock (often not set to UTC)
    has_gps: bool
    gps: pd.DataFrame  # video_t, utc, lat, lon, alt_m, speed_ms (empty if none)
    # Total acceleration (g) ~200 times a second: video_t, g (empty if none).
    accel: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["video_t", "g"])
    )
    # Where a browser can stream the video from, if not a local file (the public
    # demo streams a published clip; `path` is then its telemetry file).
    url: str | None = None
    title: str | None = None
    # Engine speed heard in the video's sound (see gears.py): video_t, rpm,
    # strength. Only filled from a telemetry file; local videos compute it on
    # demand, because that means decoding the audio.
    engine: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["video_t", "rpm", "strength"])
    )


# ------------------------------------------------------------------ telemetry files
def save_telemetry(
    video: VideoInfo, path: Path, start_s: float = 0.0, end_s: float | None = None
) -> None:
    """Write a video's GPS and accelerometer (optionally just start..end, re-timed
    to start at 0) to a small gzip JSON file. Used for the demo clip, because
    re-encoding a video drops GoPro's telemetry track."""
    end_s = video.duration_s if end_s is None else end_s

    def cut(frame: pd.DataFrame) -> pd.DataFrame:
        f = frame[(frame["video_t"] >= start_s) & (frame["video_t"] <= end_s)].copy()
        f["video_t"] = f["video_t"] - start_s
        return f

    gps, accel, engine = cut(video.gps), cut(video.accel), cut(video.engine)
    doc = {
        "version": 1,
        "duration_s": round(end_s - start_s, 3),
        "created_utc": video.created_utc.isoformat() if video.created_utc else None,
        "gps": {
            "video_t": gps["video_t"].round(3).tolist(),
            "utc": gps["utc"].map(lambda t: t.isoformat()).tolist(),
            "lat": gps["lat"].round(7).tolist(),
            "lon": gps["lon"].round(7).tolist(),
            "alt_m": gps["alt_m"].round(2).tolist(),
            "speed_ms": gps["speed_ms"].round(3).tolist(),
        },
        "accel": {
            "video_t": accel["video_t"].round(4).tolist(),
            "g": accel["g"].round(3).tolist(),
        },
    }
    if not engine.empty:
        doc["engine"] = {
            "video_t": engine["video_t"].round(3).tolist(),
            "rpm": engine["rpm"].round(0).tolist(),
            "strength": engine["strength"].round(2).tolist(),
        }
    path.write_bytes(gzip.compress(json.dumps(doc, separators=(",", ":")).encode()))


def load_telemetry(path: Path, url: str | None = None, title: str | None = None):
    """A VideoInfo from a telemetry file written by `save_telemetry`."""
    doc = json.loads(gzip.decompress(Path(path).read_bytes()))
    gps = pd.DataFrame(doc["gps"])
    # Whole seconds are written without a fraction: accept both ISO forms.
    gps["utc"] = pd.to_datetime(gps["utc"], utc=True, format="ISO8601")
    created = doc.get("created_utc")
    return VideoInfo(
        path=Path(path),
        duration_s=float(doc["duration_s"]),
        created_utc=datetime.fromisoformat(created) if created else None,
        has_gps=not gps.empty,
        gps=gps,
        accel=pd.DataFrame(doc["accel"]),
        url=url,
        title=title,
        engine=pd.DataFrame(
            doc.get("engine") or {"video_t": [], "rpm": [], "strength": []}
        ),
    )


# ------------------------------------------------------------------ MP4 boxes
def _boxes(f: BinaryIO, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            hdr = 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield kind, pos, size, hdr
        pos += size


def _read_tracks(
    f: BinaryIO, file_size: int
) -> tuple[list[Track], float, datetime | None]:
    moov = next((b for b in _boxes(f, 0, file_size) if b[0] == b"moov"), None)
    if moov is None:
        raise ValueError("Not an MP4 video (no 'moov' index found).")
    tracks: list[Track] = []
    movie_duration, created = 0.0, None

    def walk(start: int, end: int, trk: Track | None) -> None:
        nonlocal movie_duration, created
        for kind, pos, size, hdr in _boxes(f, start, end):
            body = pos + hdr
            if kind == b"trak":
                t = Track()
                tracks.append(t)
                walk(body, pos + size, t)
            elif kind in CONTAINERS:
                walk(body, pos + size, trk)
            elif kind == b"mvhd":
                f.seek(body)
                version = f.read(1)[0]
                f.read(3)
                if version == 1:
                    ctime, _m, scale, dur = struct.unpack(">QQIQ", f.read(28))
                else:
                    ctime, _m, scale, dur = struct.unpack(">IIII", f.read(16))
                movie_duration = dur / scale if scale else 0.0
                if ctime:
                    created = MP4_EPOCH + timedelta(seconds=ctime)
            elif trk is None:
                continue
            elif kind == b"hdlr":
                f.seek(body + 8)
                trk.handler = f.read(4)
            elif kind == b"mdhd":
                f.seek(body)
                version = f.read(1)[0]
                f.read(3)
                if version == 1:
                    _c, _m, trk.timescale, trk.duration = struct.unpack(
                        ">QQIQ", f.read(28)
                    )
                else:
                    _c, _m, trk.timescale, trk.duration = struct.unpack(
                        ">IIII", f.read(16)
                    )
            elif kind == b"stsd":
                f.seek(body + 8 + 4)
                trk.fmt = f.read(4)
            elif kind == b"stsz":
                f.seek(body + 4)
                fixed, count = struct.unpack(">II", f.read(8))
                trk.sample_sizes = (
                    [fixed] * count
                    if fixed
                    else list(struct.unpack(f">{count}I", f.read(4 * count)))
                )
            elif kind in (b"stco", b"co64"):
                f.seek(body + 4)
                (count,) = struct.unpack(">I", f.read(4))
                fmt = "I" if kind == b"stco" else "Q"
                width = 4 if kind == b"stco" else 8
                trk.chunk_offsets = list(
                    struct.unpack(f">{count}{fmt}", f.read(width * count))
                )
            elif kind == b"stsc":
                f.seek(body + 4)
                (count,) = struct.unpack(">I", f.read(4))
                raw = struct.unpack(f">{3 * count}I", f.read(12 * count))
                trk.sample_to_chunk = [
                    (raw[i], raw[i + 1]) for i in range(0, len(raw), 3)
                ]
            elif kind == b"stts":
                f.seek(body + 4)
                (count,) = struct.unpack(">I", f.read(4))
                raw = struct.unpack(f">{2 * count}I", f.read(8 * count))
                trk.sample_deltas = [
                    (raw[i], raw[i + 1]) for i in range(0, len(raw), 2)
                ]

    walk(moov[1] + moov[3], moov[1] + moov[2], None)
    return tracks, movie_duration, created


def _sample_offsets(t: Track) -> list[int]:
    """File offset of every sample, from the chunk tables."""
    offsets: list[int] = []
    sizes = t.sample_sizes or []
    chunks = t.chunk_offsets or []
    s2c = t.sample_to_chunk or []
    sample = 0
    for i, (first, per_chunk) in enumerate(s2c):
        last = s2c[i + 1][0] - 1 if i + 1 < len(s2c) else len(chunks)
        for chunk in range(first, last + 1):
            pos = chunks[chunk - 1]
            for _ in range(per_chunk):
                if sample >= len(sizes):
                    return offsets
                offsets.append(pos)
                pos += sizes[sample]
                sample += 1
    return offsets


def _sample_times(t: Track, n: int) -> np.ndarray:
    starts, now = [], 0
    for count, delta in t.sample_deltas or []:
        for _ in range(count):
            starts.append(now)
            now += delta
    starts = (starts + [now] * n)[:n]
    return np.array(starts, dtype=float) / (t.timescale or 1)


# ------------------------------------------------------------------ GPMF
_TYPES = {
    b"b": ("b", 1), b"B": ("B", 1), b"s": ("h", 2), b"S": ("H", 2),
    b"l": ("i", 4), b"L": ("I", 4), b"f": ("f", 4), b"d": ("d", 8),
    b"j": ("q", 8), b"J": ("Q", 8),
}  # fmt: skip


def _klv(buf: bytes, start: int = 0, end: int | None = None):
    """Walk GPMF key-length-value entries: (key, type, struct size, repeat, data)."""
    end = len(buf) if end is None else end
    pos = start
    while pos + 8 <= end:
        key, typ, ssize, repeat = struct.unpack(">4scBH", buf[pos : pos + 8])
        length = ssize * repeat
        data_start = pos + 8
        yield key, typ, ssize, repeat, data_start, length
        pos = data_start + ((length + 3) & ~3)


def _values(buf: bytes, typ: bytes, ssize: int, repeat: int, start: int) -> np.ndarray:
    fmt, width = _TYPES[typ]
    per = ssize // width
    vals = struct.unpack(f">{per * repeat}{fmt}", buf[start : start + ssize * repeat])
    return np.array(vals, dtype=float).reshape(repeat, per)


@dataclass
class _Sample:
    gps: np.ndarray | None = None  # rows: lat, lon, alt, 2D speed, 3D speed
    quality: np.ndarray | None = None  # rows: DOP, fix (GPS9 only)
    utc: datetime | None = None
    accel: np.ndarray | None = None  # rows: 3 axes, m/s²


def _scaled(v: np.ndarray, scal: np.ndarray | None) -> np.ndarray:
    if scal is None:
        return v
    if len(scal) == 1:
        return v / scal[0]
    if len(scal) == v.shape[1]:
        return v / scal
    return v


def _parse_sample(buf: bytes) -> _Sample:
    """GPS, GPS quality, UTC time and accelerometer from one GPMF sample (~1 s)."""
    out = _Sample()

    def scan(start: int, end: int) -> None:
        scal, typedef = None, None  # both apply within the current stream only
        for key, typ, ssize, repeat, data, length in _klv(buf, start, end):
            if typ == b"\x00":  # nested container (DEVC, STRM)
                scan(data, data + length)
                continue
            if key == b"SCAL" and typ in _TYPES:
                scal = _values(buf, typ, ssize, repeat, data).ravel()
            elif key == b"TYPE":
                typedef = buf[data : data + length]
            elif key == b"GPSU" and typ in (b"U", b"c"):
                text = buf[data : data + 16].decode("ascii", "replace")
                try:
                    out.utc = datetime.strptime(text[:12], "%y%m%d%H%M%S").replace(
                        tzinfo=UTC
                    ) + timedelta(seconds=float(text[12:16] or 0))
                except ValueError:
                    pass
            elif key == b"GPS5" and typ in _TYPES:
                out.gps = _scaled(_values(buf, typ, ssize, repeat, data), scal)
            elif key == b"GPS9" and typ == b"?" and typedef:
                out.gps, out.quality, utc9 = _gps9(
                    buf, data, ssize, repeat, typedef, scal
                )
                out.utc = out.utc or utc9
            elif key == b"ACCL" and typ in _TYPES and ssize // _TYPES[typ][1] == 3:
                out.accel = _scaled(_values(buf, typ, ssize, repeat, data), scal)

    scan(0, len(buf))
    return out


def _gps_from_sample(buf: bytes) -> tuple[np.ndarray | None, datetime | None]:
    """GPS rows and UTC time from one GPMF sample (kept for callers/tests)."""
    s = _parse_sample(buf)
    return s.gps, s.utc


def _gps9(buf, data, ssize, repeat, typedef, scal):
    """HERO11+ GPS9: lat, lon, alt, 2D speed, 3D speed, days since 2000, secs, DOP, fix."""
    fmt = "".join(_TYPES[bytes([c])][0] for c in typedef)
    rows = []
    for i in range(repeat):
        rows.append(
            struct.unpack(f">{fmt}", buf[data + i * ssize : data + (i + 1) * ssize])
        )
    v = np.array(rows, dtype=float)
    if scal is not None and len(scal) == v.shape[1]:
        v = v / scal
    utc = None
    if len(v):
        utc = datetime(2000, 1, 1, tzinfo=UTC) + timedelta(
            days=v[0, 5], seconds=v[0, 6]
        )
    quality = v[:, 7:9] if v.shape[1] >= 9 else None  # DOP, fix (0 none, 2 2D, 3 3D)
    return v[:, :5], quality, utc


VIDEO_SUFFIXES = {".mp4", ".mov"}


def find_videos(folders: list[Path]) -> list[Path]:
    """MP4/MOV files in `folders` (and one level of subfolders)."""
    out = []
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in list(folder.glob("*")) + list(folder.glob("*/*")):
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES:
                out.append(p)
    return sorted(set(out))


def overlap_s(video: VideoInfo, ride: pd.DataFrame) -> float:
    """Seconds the video's GPS clock overlaps the ride (0 if none, or no GPS)."""
    if not video.has_gps:
        return 0.0
    g = video.gps["utc"].dropna()
    if g.empty:
        return 0.0
    start = max(g.min(), ride["time"].iloc[0])
    end = min(g.max(), ride["time"].iloc[-1])
    return max(0.0, (end - start).total_seconds())


def _cam_secs(video: VideoInfo, ride: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = video.gps.dropna(subset=["utc"])
    t0 = ride["time"].iloc[0]
    return (g["utc"] - t0).dt.total_seconds().to_numpy(), g["video_t"].to_numpy()


def align(video: VideoInfo, ride: pd.DataFrame) -> tuple[float, float]:
    """How far the watch's GPS runs behind the camera's (seconds), and how well
    the two then agree (median distance, metres).

    Watches smooth their 1 Hz GPS, so they typically trail the camera by 1-3 s.
    A small median distance (under ~10 m) means the camera was on the same bike.
    """
    g = video.gps.dropna(subset=["utc"])
    t_cam, _ = _cam_secs(video, ride)
    t_ride = (ride["time"] - ride["time"].iloc[0]).dt.total_seconds().to_numpy()
    lat, lon = ride["lat"].to_numpy(), ride["lon"].to_numpy()
    cos0 = np.cos(np.radians(lat[0]))

    def spread(lag: float) -> float:
        tc = t_cam + lag
        both = (t_ride >= tc.min()) & (t_ride <= tc.max())
        if both.sum() < 10:
            return np.inf
        la = np.interp(t_ride[both], tc, g["lat"].to_numpy())
        lo = np.interp(t_ride[both], tc, g["lon"].to_numpy())
        return float(
            np.median(
                np.hypot((lat[both] - la) * 111_320, (lon[both] - lo) * 111_320 * cos0)
            )
        )

    coarse = min(np.arange(-30, 30.01, 1.0), key=spread)
    fine = min(np.arange(coarse - 1, coarse + 1.01, 0.05), key=spread)
    return float(fine), spread(fine)


def ride_to_video(t_ride: np.ndarray, video: VideoInfo, ride: pd.DataFrame, lag: float):
    """Video time (s) showing the moment `t_ride` seconds into the ride (NaN if not filmed)."""
    t_cam, video_t = _cam_secs(video, ride)
    t = np.asarray(t_ride, dtype=float) - lag
    out = np.interp(t, t_cam, video_t)
    out[(t < t_cam.min()) | (t > t_cam.max())] = np.nan
    return out


def video_to_ride(
    video_t: np.ndarray, video: VideoInfo, ride: pd.DataFrame, lag: float
):
    """Ride time (s from its start) shown at `video_t` seconds into the video."""
    t_cam, vt = _cam_secs(video, ride)
    out = np.interp(np.asarray(video_t, dtype=float), vt, t_cam) + lag
    out[(video_t < vt.min()) | (video_t > vt.max())] = np.nan
    return out


def read_video(path: Path) -> VideoInfo:
    """Duration, camera clock and (if present) the GPS track of a GoPro MP4."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        tracks, duration, created = _read_tracks(f, size)
        meta = next(
            (
                t
                for t in tracks
                if t.fmt == b"gpmd" or (t.handler == b"meta" and t.sample_sizes)
            ),
            None,
        )
        empty = pd.DataFrame(
            columns=["video_t", "utc", "lat", "lon", "alt_m", "speed_ms"]
        )
        no_accel = pd.DataFrame(columns=["video_t", "g"])
        if meta is None or not meta.sample_sizes:
            return VideoInfo(path, duration, created, False, empty, no_accel)
        offsets = _sample_offsets(meta)
        times = _sample_times(meta, len(offsets))
        sizes = meta.sample_sizes
        frames, accel_frames = [], []
        for k, (pos, n) in enumerate(zip(offsets, sizes, strict=False)):
            f.seek(pos)
            s = _parse_sample(f.read(n))
            dt = (times[k + 1] - times[k]) if k + 1 < len(times) else 1.0
            if s.accel is not None and len(s.accel):
                at = times[k] + np.arange(len(s.accel)) * (dt / len(s.accel))
                # Total acceleration in g, whatever way the camera is mounted.
                g = np.linalg.norm(s.accel, axis=1) / 9.80665
                accel_frames.append(pd.DataFrame({"video_t": at, "g": g}))
            rows, utc = s.gps, s.utc
            if rows is None or not len(rows):
                continue
            local_t = times[k] + np.arange(len(rows)) * (dt / len(rows))
            frame = pd.DataFrame(
                {
                    "video_t": local_t,
                    "utc": [
                        utc + timedelta(seconds=float(x - times[k])) if utc else None
                        for x in local_t
                    ],
                    "lat": rows[:, 0],
                    "lon": rows[:, 1],
                    "alt_m": rows[:, 2],
                    "speed_ms": rows[:, 3],
                }
            )
            if s.quality is not None:
                frame["dop"] = s.quality[:, 0]
                frame["fix"] = s.quality[:, 1]
            frames.append(frame)
    accel = pd.concat(accel_frames, ignore_index=True) if accel_frames else no_accel
    if not frames:
        return VideoInfo(path, duration, created, False, empty, accel)
    gps = pd.concat(frames, ignore_index=True)
    # Before a satellite lock the camera reports 0,0: drop those.
    gps = gps[(gps["lat"].abs() > 0.001) | (gps["lon"].abs() > 0.001)]
    # GPS9 also says how good each fix is: keep 2D/3D fixes with decent precision.
    if "fix" in gps:
        gps = gps[(gps["fix"] >= 2) & (gps["dop"] <= 5)]
    gps = gps.reset_index(drop=True)
    gps["utc"] = pd.to_datetime(gps["utc"], utc=True)
    return VideoInfo(path, duration, created, not gps.empty, gps, accel)
