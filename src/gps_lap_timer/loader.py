"""Load GPS tracks from Garmin GPX or FIT files into a common table.

Every loader returns a pandas DataFrame with columns:
    time (timezone-aware UTC datetime), lat, lon (decimal degrees)
plus, when recorded, device_speed_ms (the watch's speed, m/s; FIT only),
heart_rate (bpm) and alt_m (altitude, metres); sorted by time. A FIT file's
total calories, as Garmin computed them, are in `df.attrs["calories"]`., with duplicate timestamps and points without a position removed.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import fitdecode
import gpxpy
import pandas as pd

SEMICIRCLE_TO_DEG = 180.0 / 2**31


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    attrs = dict(df.attrs)
    if df.empty:
        raise ValueError(
            "No GPS points with a position and time were found in the file."
        )
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.dropna(subset=["time", "lat", "lon"])
    df = df.sort_values("time").drop_duplicates(subset="time").reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("The file needs at least two GPS points.")
    optional = [
        c
        for c in ("device_speed_ms", "heart_rate", "alt_m")
        if c in df and df[c].notna().any()
    ]
    out = df[["time", "lat", "lon", *optional]].copy()
    out.attrs = attrs
    return out


def _gpx_hr(point) -> float | None:
    """Heart rate from a Garmin TrackPointExtension (<gpxtpx:hr>), if present."""
    for ext in point.extensions or []:
        for el in ext.iter():
            if el.tag.split("}")[-1] == "hr" and el.text:
                try:
                    return float(el.text)
                except ValueError:
                    return None
    return None


def load_gpx(data: bytes) -> pd.DataFrame:
    gpx = gpxpy.parse(io.StringIO(data.decode("utf-8", errors="replace")))
    rows = [
        {
            "time": p.time,
            "lat": p.latitude,
            "lon": p.longitude,
            "alt_m": p.elevation,
            "heart_rate": _gpx_hr(p),
        }
        for track in gpx.tracks
        for segment in track.segments
        for p in segment.points
        if p.time is not None
    ]
    cols = ["time", "lat", "lon", "alt_m", "heart_rate"]
    return _clean(pd.DataFrame(rows, columns=cols))


def load_fit(data: bytes) -> pd.DataFrame:
    rows = []
    calories = None
    with fitdecode.FitReader(io.BytesIO(data)) as fit:
        for frame in fit:
            if not isinstance(frame, fitdecode.FitDataMessage):
                continue
            if frame.name == "session":
                kcal = frame.get_value("total_calories", fallback=None)
                if kcal is not None:
                    calories = (calories or 0) + float(kcal)
                continue
            if frame.name != "record":
                continue
            if not (
                frame.has_field("timestamp")
                and frame.has_field("position_lat")
                and frame.has_field("position_long")
            ):
                continue
            lat = frame.get_value("position_lat")
            lon = frame.get_value("position_long")
            ts = frame.get_value("timestamp")
            if lat is None or lon is None or ts is None:
                continue
            speed = frame.get_value("enhanced_speed", fallback=None)
            if speed is None:
                speed = frame.get_value("speed", fallback=None)
            alt = frame.get_value("enhanced_altitude", fallback=None)
            if alt is None:
                alt = frame.get_value("altitude", fallback=None)
            rows.append(
                {
                    "time": ts,
                    "lat": lat * SEMICIRCLE_TO_DEG,
                    "lon": lon * SEMICIRCLE_TO_DEG,
                    # The watch's own speed reading (m/s): smoother than position deltas.
                    "device_speed_ms": speed,
                    "heart_rate": frame.get_value("heart_rate", fallback=None),
                    "alt_m": alt,
                }
            )
    cols = ["time", "lat", "lon", "device_speed_ms", "heart_rate", "alt_m"]
    df = pd.DataFrame(rows, columns=cols)
    if calories is not None:
        df.attrs["calories"] = calories  # Garmin's total for the whole activity
    return _clean(df)


SUPPORTED = (".gpx", ".fit", ".zip", ".csv")
MAX_UNZIPPED_BYTES = 200 * 1024 * 1024  # far bigger than any real activity

# A minimal ride format: just what the analysis uses, nothing about the rider.
# Used for the shareable demo, where raw Garmin files (which also carry the
# owner's profile: weight, height, resting heart rate) mustn't be published.
CSV_HEADER = "# gps-lap-timer ride v1"
CSV_COLUMNS = ["time", "lat", "lon", "alt_m", "device_speed_ms", "heart_rate"]


def to_ride_csv(df: pd.DataFrame) -> str:
    """Write a loaded ride as a ride CSV (only the columns the analysis needs)."""
    out = df.reindex(columns=CSV_COLUMNS).copy()
    out["time"] = pd.to_datetime(out["time"], utc=True).dt.strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    out["lat"] = out["lat"].round(7)
    out["lon"] = out["lon"].round(7)
    lines = [CSV_HEADER]
    if df.attrs.get("calories") is not None:
        lines.append(f"# calories: {float(df.attrs['calories']):.0f}")
    return "\n".join(lines) + "\n" + out.to_csv(index=False, lineterminator="\n")


def load_csv(data: bytes) -> pd.DataFrame:
    """Read a ride CSV written by `to_ride_csv`."""
    text = data.decode("utf-8", errors="replace")
    if not text.startswith(CSV_HEADER):
        raise ValueError("Not a gps-lap-timer ride CSV.")
    calories = None
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        if line.startswith("# calories:"):
            try:
                calories = float(line.split(":", 1)[1])
            except ValueError:
                calories = None
    df = pd.read_csv(io.StringIO(text), comment="#")
    missing = {"time", "lat", "lon"} - set(df.columns)
    if missing:
        raise ValueError(f"Ride CSV is missing columns: {', '.join(sorted(missing))}")
    df = df.reindex(columns=CSV_COLUMNS)
    if calories is not None:
        df.attrs["calories"] = calories
    return _clean(df)


def _from_zip(data: bytes) -> tuple[str, bytes]:
    """Pull the activity out of a Garmin 'Export Original' zip."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [
            m
            for m in zf.infolist()
            if not m.is_dir() and Path(m.filename).suffix.lower() in (".fit", ".gpx")
        ]
        if not members:
            raise ValueError("The zip file doesn't contain a .fit or .gpx activity.")
        member = members[0]
        if member.file_size > MAX_UNZIPPED_BYTES:
            raise ValueError("The activity inside the zip is too large.")
        return member.filename, zf.read(member)


def load_track(name: str, data: bytes) -> pd.DataFrame:
    """Load a track, choosing the parser from the file extension."""
    suffix = Path(name).suffix.lower()
    if suffix == ".zip":
        name, data = _from_zip(data)
        suffix = Path(name).suffix.lower()
    if suffix == ".gpx":
        return load_gpx(data)
    if suffix == ".fit":
        return load_fit(data)
    if suffix == ".csv":
        return load_csv(data)
    raise ValueError(
        f"Unsupported file type '{suffix}'. Use a .gpx, .fit or .zip file."
    )


def activity_date(path: Path) -> str:
    """YYYY-MM-DD the activity happened: from a date-prefixed file name (as the
    Garmin fetch saves them), otherwise the file's modified date."""
    m = re.match(r"(\d{4}-\d{2}-\d{2})", path.name)
    if m:
        return m.group(1)
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")


def list_activities(folder: Path) -> list[Path]:
    """Activity files in `folder` (and its subfolders), newest activity first."""
    if not folder.is_dir():
        return []
    files = [
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
    ]
    # Same day: Garmin activity ids rise over time, so name order is time order.
    return sorted(files, key=lambda p: (activity_date(p), p.name), reverse=True)
