"""Browser UI for the GPS lap timer (run with `uv run gps-lap-timer`)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from struct import error as struct_error

# Let this file be run directly (e.g. chosen as the main file on Streamlit Cloud):
# make the package importable, and in a copy that has the demo rides but no
# personal activities folder (the public repo), behave like streamlit_app.py.
_HERE = Path(__file__).resolve()
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))
_ROOT = _HERE.parents[2]
if (
    "GPS_LAP_TIMER_DEMO" not in os.environ
    and not (_ROOT / "activities").is_dir()
    and (_ROOT / "demo_rides").is_dir()
):
    os.environ.update(
        {
            "GPS_LAP_TIMER_DEMO": "1",
            "GPS_LAP_TIMER_ACTIVITIES": str(_ROOT / "demo_rides"),
            "GPS_LAP_TIMER_TRACKS": str(_ROOT / "demo_tracks.json"),
            "GPS_LAP_TIMER_FOOD_DIR": str(_ROOT / "no-food-data"),
            "GPS_LAP_TIMER_DEMO_VIDEOS": str(_ROOT / "demo_videos" / "videos.json"),
            "GPS_LAP_TIMER_WEATHER_CACHE": str(_ROOT / "demo_weather.json"),
            "LAP_TIMER_DATABASE_URL": "",
        }
    )

import fitdecode
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg
import streamlit as st
import streamlit.components.v1 as components
from branca.colormap import LinearColormap
from gpxpy.gpx import GPXException
from streamlit_folium import st_folium

from gps_lap_timer.airtime import (
    JUMP_TYPES,
    find_airtime,
    group_jumps,
    jump_shape,
    place_jumps,
    suggest_type,
)
from gps_lap_timer.analysis import Settings, analyse, settings_for
from gps_lap_timer.body import has_hr, hr_band_minutes, lap_body
from gps_lap_timer.coach import (
    coach,
    fastest_line,
    ideal_lap,
    split_marks,
    split_times,
)
from gps_lap_timer.corners import (
    MAX_CORNERS,
    corner_summary,
    corner_times,
    find_corners,
    lap_vs_lap,
)
from gps_lap_timer.db import connect as db_connect
from gps_lap_timer.db import database_url, describe, ensure_schema, save_ride
from gps_lap_timer.demo import demo_gpx
from gps_lap_timer.fuse import fuse, gopro_share
from gps_lap_timer.garmin import fetch_recent
from gps_lap_timer.gears import BIKE as GEAR_BIKE
from gps_lap_timer.gears import engine_for_video, ffmpeg_available, gear_track
from gps_lap_timer.gopro import (
    VideoInfo,
    align,
    find_videos,
    load_telemetry,
    overlap_s,
    read_video,
    ride_to_video,
)
from gps_lap_timer.jumps import (
    align_offset,
    crest_laps,
    drift_correction,
    elevation_profile,
    find_crests,
    has_altitude,
    track_profile,
)
from gps_lap_timer.laps import (
    add_metrics,
    auto_gate,
    clean_laps,
    find_crossings,
    format_time,
    gate_at,
    gate_latlon,
    lap_on_grid,
    lap_points,
    lap_table,
    section_passes,
)
from gps_lap_timer.loader import activity_date, list_activities, load_track
from gps_lap_timer.nutrition import (
    food_dir,
    food_summary,
    fuel_notes,
    load_diary,
    load_garmin_day,
    local_offset,
    logged_timeline,
    meal_totals,
    ride_day,
)
from gps_lap_timer.starts import find_starts, holeshot_times
from gps_lap_timer.tracks import (
    delete_track,
    index_for_line,
    line_at,
    load_tracks,
    match_track,
    save_track,
    track_history,
    track_laps,
)
from gps_lap_timer.units import ALL, US
from gps_lap_timer.videoplayer import build_timeline, player_html
from gps_lap_timer.videoserve import VideoServer, default_video_folders
from gps_lap_timer.views import (
    V_BODY,
    V_COMPARE,
    V_CORNERS,
    V_DAYS,
    V_ELEV,
    V_FOOD,
    V_HISTORY,
    V_JUMPS,
    V_LINES,
    V_PROFILE,
    V_STARTS,
    V_VIDEO,
    VIEWS,
)
from gps_lap_timer.weather import SOURCE as WEATHER_SOURCE
from gps_lap_timer.weather import ride_hourly, ride_temperature

LAP_COLOURS = px.colors.qualitative.Plotly
ACTIVITIES_DIR = Path(
    os.environ.get("GPS_LAP_TIMER_ACTIVITIES", Path(__file__).parents[2] / "activities")
)
CHART_MARGIN = {"l": 0, "r": 0, "t": 30, "b": 0}
# Public demo (streamlit_app.py sets this): sample rides only; nothing personal
# (Garmin download, database, food diary) and nothing saved.
DEMO = os.environ.get("GPS_LAP_TIMER_DEMO") == "1"

st.set_page_config(page_title="GPS Lap Timer", page_icon="🏁", layout="wide")


@st.cache_data(show_spinner="Reading GPS file…")
def prepare(name: str, data: bytes) -> pd.DataFrame:
    return add_metrics(load_track(name, data))


@st.cache_data(show_spinner=False)
def prepare_file(path: str, mtime: float) -> pd.DataFrame:
    p = Path(path)
    return add_metrics(load_track(p.name, p.read_bytes()))


def nearest_index(df: pd.DataFrame, lat: float, lon: float) -> int:
    cos0 = math.cos(math.radians(lat))
    d2 = ((df["lat"] - lat) ** 2) + ((df["lon"] - lon) * cos0) ** 2
    return int(np.argmin(d2.to_numpy()))


def corner_marker(number: int | str, colour: str, tooltip: str, lat, lon):
    return folium.Marker(
        [lat, lon],
        tooltip=tooltip,
        icon=folium.DivIcon(
            icon_size=(24, 24),
            icon_anchor=(12, 12),
            html=(
                '<div style="width:24px;height:24px;border-radius:12px;'
                f"background:{colour};color:#fff;font:bold 12px sans-serif;"
                "display:flex;align-items:center;justify-content:center;"
                f'border:2px solid #fff">{number}</div>'
            ),
        ),
    )


def vlines(fig: go.Figure, xs: list[float], prefix: str = "C") -> None:
    """Dotted marker lines; one layout update (plotly's add_vline is slow per call)."""
    fig.update_layout(
        shapes=[
            {
                "type": "line",
                "x0": x,
                "x1": x,
                "yref": "paper",
                "y0": 0,
                "y1": 1,
                "line": {"color": "#ff8c00", "dash": "dot", "width": 1},
            }
            for x in xs
        ],
        annotations=[
            {
                "x": x,
                "y": 1,
                "yref": "paper",
                "text": f"{prefix}{n}",
                "showarrow": False,
                "yanchor": "bottom",
                "font": {"color": "#ff8c00"},
            }
            for n, x in enumerate(xs, start=1)
        ],
    )


# ---------------------------------------------------------------- sidebar: file
st.sidebar.title("🏁 GPS Lap Timer")
DEMO_LOOP = "Demo loop (generated)"
activities = list_activities(ACTIVITIES_DIR)
labels = {
    (
        str(p.relative_to(ACTIVITIES_DIR))
        if p.name.startswith(activity_date(p))
        else f"{p.relative_to(ACTIVITIES_DIR)}  ·  {activity_date(p)}"
    ): p
    for p in activities
}
choice = st.sidebar.selectbox(
    "Activity",
    [*labels, DEMO_LOOP],
    help=f"Lists .gpx, .fit and .zip files in {ACTIVITIES_DIR}",
)
with st.sidebar.expander("Add a file"):
    upload = st.file_uploader(
        "Garmin activity file",
        type=["gpx", "fit", "zip"],
        help="In Garmin Connect, open the activity, click the ⚙ gear and choose "
        "'Export to GPX' or 'Export Original'.",
    )
    if DEMO:
        st.caption(
            "Try your own ride: a Garmin .fit (or the .zip from 'Export Original') or "
            ".gpx. It's only analysed for you, in this browser session, and not kept."
        )
    else:
        st.caption(
            f"Or copy files into `{ACTIVITIES_DIR}` and they'll appear in the list."
        )
if not DEMO and st.sidebar.button(
    "⬇ Get new rides from Garmin",
    width="stretch",
    help="Downloads GPS activities from the last 30 days that aren't here yet, using "
    "the Garmin login saved by the garmin-connect project.",
):
    with st.sidebar, st.spinner("Downloading from Garmin Connect…"):
        try:
            new_files = fetch_recent(ACTIVITIES_DIR, days=30)
        except SystemExit as exc:  # garmin.connect() exits with a readable message
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001 - show any Garmin/network failure
            st.error(f"Garmin download failed: {type(exc).__name__}")
        else:
            st.session_state.fetch_result = (
                f"Downloaded {len(new_files)} new ride(s)."
                if new_files
                else "No new rides with GPS in the last 30 days."
            )
            st.rerun()
if msg := st.session_state.pop("fetch_result", None):
    st.sidebar.success(msg)
if upload is not None:
    name, data = upload.name, upload.getvalue()
elif choice != DEMO_LOOP:
    path = labels[choice]
    name, data = path.name, path.read_bytes()
else:
    if not activities:
        st.sidebar.info(f"No activities yet. Copy Garmin files into {ACTIVITIES_DIR}.")
    name, data = "demo.gpx", demo_gpx()

try:
    df = prepare(name, data)
except (ValueError, fitdecode.FitError, GPXException, zipfile.BadZipFile) as exc:
    st.error(f"Could not read that file: {exc}")
    st.stop()

file_id = hashlib.sha1(data).hexdigest()
raw_file_id = file_id  # the ride file itself (file_id also says which GPS is used)
total_kcal = df.attrs.get("calories")


# ---------------------------------------------------------------- GoPro videos of this ride
@st.cache_data(show_spinner=False, max_entries=500)
def video_meta(path: str, mtime: float, size: int) -> VideoInfo | None:
    """GoPro telemetry for one file (cached until the file changes)."""
    try:
        return read_video(Path(path))
    except (ValueError, OSError, struct_error, KeyError, IndexError):
        return None  # not a readable MP4, or no usable index


@st.cache_data(show_spinner=False)
def demo_video(telemetry: str, mtime: float, url: str, title: str) -> VideoInfo:
    return load_telemetry(Path(telemetry), url=url, title=title)


def demo_videos() -> list[VideoInfo]:
    """The public demo's published clips: a list of {title, url, telemetry}."""
    manifest = os.environ.get("GPS_LAP_TIMER_DEMO_VIDEOS")
    if not manifest or not Path(manifest).is_file():
        return []
    base = Path(manifest).parent
    out = []
    for item in json.loads(Path(manifest).read_text(encoding="utf-8")):
        tele = base / item["telemetry"]
        if tele.is_file():
            out.append(
                demo_video(str(tele), tele.stat().st_mtime, item["url"], item["title"])
            )
    return out


def videos_of_ride(ride_df: pd.DataFrame) -> list[tuple[VideoInfo, float]]:
    """Videos whose GPS clock overlaps this ride, longest overlap first."""
    if DEMO:
        found = [(v, s) for v in demo_videos() if (s := overlap_s(v, ride_df)) > 5]
        return sorted(found, key=lambda x: -x[1])
    found = []
    for p in find_videos(
        st.session_state.get("video_folders") or default_video_folders()
    ):
        try:
            stat = p.stat()
        except OSError:
            continue
        info = video_meta(str(p), stat.st_mtime, stat.st_size)
        if info is not None and (secs := overlap_s(info, ride_df)) > 5:
            found.append((info, secs))
    return sorted(found, key=lambda x: -x[1])


@st.cache_data(show_spinner=False)
def video_alignment(path: str, mtime: float, ride_id: str, _video, _ride) -> tuple:
    """(watch GPS delay s, median distance m) between a video and the watch track."""
    return align(_video, _ride)


def synced_videos(
    ride_df: pd.DataFrame, ride_id: str, vids: list[tuple[VideoInfo, float]]
) -> list[tuple[VideoInfo, float]]:
    """Videos filmed on this bike (GPS within ~12 m of the watch), with their delay."""
    out = []
    for info, _secs in vids:
        lag, spread = video_alignment(
            str(info.path), info.path.stat().st_mtime, ride_id, info, ride_df
        )
        if spread <= 12:
            out.append((info, lag))
    return out


@st.cache_data(show_spinner="Combining watch and GoPro data…")
def fused_ride(ride_id: str, video_keys: tuple, _watch, _synced) -> pd.DataFrame:
    """The ride with GoPro 10 Hz GPS wherever it filmed (cached per ride + videos)."""
    return add_metrics(fuse(_watch, _synced))


watch_df = df  # the watch's own track (alignment always uses this)
with st.spinner("Checking for GoPro videos of this ride…"):
    ride_videos = videos_of_ride(watch_df)
synced = synced_videos(watch_df, raw_file_id, ride_videos) if ride_videos else []
use_gopro = bool(synced) and st.sidebar.toggle(
    "🎥 Use GoPro GPS where filmed",
    value=True,
    help="Where a GoPro on your bike was recording, use its GPS (10 times a second) "
    "for position, speed, laps and corners instead of the watch's (once a second). "
    "Heart rate, calories and elevation still come from the watch, and the watch "
    "covers anything the camera didn't film.",
)
if use_gopro:
    keys = tuple(
        (str(i.path), i.path.stat().st_mtime, round(lag, 3)) for i, lag in synced
    )
    df = fused_ride(raw_file_id, keys, watch_df, synced)
    file_id = f"{raw_file_id}+gopro"  # lines are placed afresh on the combined track
track_box = st.sidebar.container(border=True)  # filled in below, once lines are set
# Database status, filled in below (no box at all in the public demo).
db_box = st.sidebar.container(border=not DEMO)

u = st.sidebar.radio("Units", ALL, format_func=lambda x: x.name, horizontal=True)

# ---------------------------------------------------------------- sidebar: lines
st.sidebar.subheader("Start/finish line")
if u == US:
    gate_width = u.m_from_short(
        st.sidebar.slider("Line width (ft)", 15, 330, 65, step=5)
    )
else:
    gate_width = st.sidebar.slider("Line width (m)", 5, 100, 20, step=5)
min_lap = st.sidebar.slider(
    "Ignore laps shorter than (s)",
    5,
    300,
    30,
    step=5,
    help="Stops GPS wobble at the line from counting as extra laps.",
)
tolerance_pct = st.sidebar.slider(
    "Clean lap = within ±% of typical lap",
    5,
    100,
    25,
    step=5,
    help="Laps slower than this are marked as stops (pits, crashes, missed line); "
    "faster ones as short (cut-throughs, GPS glitches). Neither counts toward "
    "best or average lap.",
)
tolerance = tolerance_pct / 100


@st.cache_data(show_spinner="Finding the best place for the start/finish line…")
def find_auto_gate(
    _df: pd.DataFrame, file_id: str, width: float, min_lap: float, tol: float
) -> int | None:
    return auto_gate(_df, width_m=width, min_lap_s=min_lap, tolerance=tol)


def place_line_automatically() -> None:
    idx = find_auto_gate(df, file_id, gate_width, min_lap, tolerance)
    st.session_state.gate_idx = idx if idx is not None else 0
    st.session_state.auto_found = idx is not None


def apply_track(track: dict) -> bool:
    """Put a saved track's lines on this activity. False if it doesn't ride through."""
    idx = index_for_line(df, track["start"])
    if idx is None:
        return False
    st.session_state.gate_idx = idx
    st.session_state.auto_found = True
    for key in ("sec_start", "sec_end", "holeshot"):
        line = track.get(key)
        st.session_state[key] = index_for_line(df, line) if line else None
    return True


if st.session_state.get("file_id") != file_id:
    st.session_state.file_id = file_id
    st.session_state.last_click = None
    st.session_state.sec_start = None
    st.session_state.sec_end = None
    st.session_state.holeshot = None
    st.session_state.track = match_track(df, load_tracks())
    if not (st.session_state.track and apply_track(st.session_state.track)):
        st.session_state.track = None
        place_line_automatically()

CLICK_LAP, CLICK_SEC_START, CLICK_SEC_END, CLICK_HOLESHOT = (
    "Start/finish line",
    "Section start",
    "Section end",
    "Holeshot line",
)
click_target = st.sidebar.radio(
    "Clicking the map places the…",
    [CLICK_LAP, CLICK_SEC_START, CLICK_SEC_END, CLICK_HOLESHOT],
    help="Section: time a stretch you ride through but don't lap on its own (e.g. a "
    "second track joined to the main one); start where you enter, end where you "
    "leave. Holeshot line: put it at the first turn after the start gate; every "
    "start is timed from launch to that line (see Starts).",
)

if st.sidebar.button("📍 Auto-place line", width="stretch"):
    place_line_automatically()
if not st.session_state.get("auto_found", True):
    st.sidebar.caption("Couldn't find repeated laps automatically — click the map.")
st.sidebar.caption("Or click the map to move the line, and fine-tune it here.")
st.session_state.gate_idx = st.sidebar.slider(
    "Position along the track (GPS point)", 0, len(df) - 1, st.session_state.gate_idx
)

st.sidebar.subheader("Section")
sec_start, sec_end = st.session_state.sec_start, st.session_state.sec_end
if sec_start is None or sec_end is None:
    st.sidebar.caption(
        "Not set. Choose 'Section start' / 'Section end' above, then click the map."
    )
else:
    st.sidebar.caption(f"Start at GPS point {sec_start}, end at {sec_end}.")
if (sec_start is not None or sec_end is not None) and st.sidebar.button(
    "Clear section", width="stretch"
):
    st.session_state.sec_start = st.session_state.sec_end = None
    st.rerun()

# ---------------------------------------------------------------- sidebar: track library
with track_box:
    current_track = st.session_state.get("track")
    if current_track:
        st.markdown(f"**🏁 Track: {current_track['name']}**")
        st.caption(
            "Recognised from its saved start/finish line; its lines were put in place. "
            "Move a line and save again to update the track."
        )
    else:
        st.markdown("**🏁 Track: not saved yet**")
        st.caption(
            "Once the start/finish line (and any section) is where you want it, name "
            "the track and save. Every ride through that line, now and in future, is "
            "then recognised automatically and added to Track history."
        )
    track_name = (
        ""
        if DEMO
        else st.text_input(
            "Track name",
            value=current_track["name"] if current_track else "",
            placeholder="e.g. Bluff Creek small track",
        )
    )
    if DEMO:
        st.caption("Saving tracks is turned off in this demo.")
    elif st.button(
        "💾 Save track" if not current_track else "💾 Update track",
        width="stretch",
        disabled=not track_name.strip(),
    ):
        saved = {
            "name": track_name.strip(),
            "start": line_at(df, st.session_state.gate_idx),
            "width_m": float(gate_width),
        }
        if sec_start is not None and sec_end is not None:
            saved["sec_start"] = line_at(df, sec_start)
            saved["sec_end"] = line_at(df, sec_end)
        if st.session_state.get("holeshot") is not None:
            saved["holeshot"] = line_at(df, st.session_state.holeshot)
        save_track(saved)
        st.session_state.track = saved
        st.success(f"Saved {saved['name']}.")
    if not DEMO and current_track and st.button("Forget this track", width="stretch"):
        delete_track(current_track["name"])
        st.session_state.track = None
        st.rerun()

# ---------------------------------------------------------------- analysis
gate = gate_at(df, st.session_state.gate_idx, gate_width)
crossings = find_crossings(df, gate, min_lap_s=min_lap)
laps = lap_table(df, crossings, tolerance=tolerance)
clean = clean_laps(laps)
body = lap_body(df, laps, total_kcal) if len(laps) else pd.DataFrame()

sec_start_gate = gate_at(df, sec_start, gate_width) if sec_start is not None else None
sec_end_gate = gate_at(df, sec_end, gate_width) if sec_end is not None else None
holeshot_idx = st.session_state.get("holeshot")
holeshot_gate = (
    gate_at(df, holeshot_idx, gate_width) if holeshot_idx is not None else None
)
passes = (
    section_passes(df, sec_start_gate, sec_end_gate)
    if sec_start_gate and sec_end_gate
    else None
)

# Corners come from the best clean lap's shape; every clean lap is timed through them.
too_many_corners = False
if len(clean):
    ref_lap = clean.loc[clean["time_s"].idxmin()]
    corners = find_corners(df, ref_lap)
    too_many_corners = len(corners) > MAX_CORNERS
    if too_many_corners:
        corners = []
    ctimes = corner_times(df, clean, corners, width_m=gate_width)
else:
    ref_lap, corners, ctimes = None, [], pd.DataFrame()


# ---------------------------------------------------------------- database
def save_to_db(
    url: str, ride_id: str, file_name: str, ride_df: pd.DataFrame, s: Settings
) -> None:
    """Analyse a ride with settings `s` and replace its rows in the database."""
    result = analyse(ride_df, s, ride_df.attrs.get("calories"))
    start = ride_df["time"].iloc[0]
    day, _ = ride_day(start)
    try:
        hourly = ride_hourly(ride_df)  # air temperature (cached weather history)
    except (OSError, ValueError):
        hourly = None
    with db_connect(url) as conn:
        ensure_schema(conn)
        save_ride(
            conn,
            ride_id=ride_id,
            file_name=file_name,
            activity_date=pd.Timestamp(day).date(),
            df=ride_df,
            result=result,
            food=food_summary(start),
            weather=hourly,
            weather_source=WEATHER_SOURCE,
        )


with db_box:
    db_url = None if DEMO else database_url()
    if DEMO:
        pass  # the public demo never saves anything
    elif not db_url:
        st.markdown("**🗄️ Database**")
        st.caption(
            "Not set up yet. Run this once in a terminal (in the project folder), "
            "then restart the app:"
        )
        st.code("uv run gps-lap-timer-db-setup", language="powershell")
    elif name == "demo.gpx" and upload is None:
        st.markdown("**🗄️ Database**")
        st.caption(f"Connected to {describe(db_url)}. The demo loop isn't saved.")
    else:
        st.markdown("**🗄️ Database**")
        current = Settings(
            gate_idx=st.session_state.gate_idx,
            width_m=float(gate_width),
            min_lap_s=float(min_lap),
            tolerance=tolerance,
            sec_start=sec_start,
            sec_end=sec_end,
            holeshot=holeshot_idx,
            track_name=(st.session_state.get("track") or {}).get("name"),
        )
        save_key = (file_id, repr(current))
        if st.session_state.get("saved_key") != save_key:
            try:
                save_to_db(db_url, file_id, name, df, current)
            except psycopg.Error as exc:
                st.session_state.saved_note = (
                    f"⚠️ Couldn't save: {type(exc).__name__}. Is PostgreSQL running?"
                )
            else:
                st.session_state.saved_note = (
                    f"✓ This ride is saved in {describe(db_url)} "
                    f"({pd.Timestamp.now():%I:%M %p})."
                )
            st.session_state.saved_key = save_key
        st.caption(st.session_state.get("saved_note", ""))
        if st.button(
            "Save all rides",
            width="stretch",
            help="Analyse and save every ride in the activities folder, using saved "
            "track lines where a ride matches a track (auto-placed lines otherwise).",
        ):
            tracks_saved = load_tracks()
            files = list_activities(ACTIVITIES_DIR)
            bar = st.progress(0.0, text="Saving rides…")
            done, skipped = 0, []
            for i, path in enumerate(files, start=1):
                try:
                    ride_df = prepare_file(str(path), path.stat().st_mtime)
                    rid = hashlib.sha1(path.read_bytes()).hexdigest()
                    # Same as opening the ride: GoPro 10 Hz GPS where it filmed.
                    vids = videos_of_ride(ride_df)
                    on_bike = synced_videos(ride_df, rid, vids) if vids else []
                    if on_bike:
                        keys = tuple(
                            (str(i.path), i.path.stat().st_mtime, round(lg, 3))
                            for i, lg in on_bike
                        )
                        ride_df = fused_ride(rid, keys, ride_df, on_bike)
                    s = settings_for(ride_df, match_track(ride_df, tracks_saved))
                    if s is None:
                        skipped.append(path.name)
                    else:
                        save_to_db(db_url, rid, path.name, ride_df, s)
                        done += 1
                except (ValueError, OSError, fitdecode.FitError, GPXException) as exc:
                    skipped.append(f"{path.name} ({type(exc).__name__})")
                except psycopg.Error as exc:
                    st.error(f"Database error: {type(exc).__name__}")
                    break
                bar.progress(i / len(files), text=f"Saved {done} of {len(files)}")
            st.success(f"Saved {done} ride(s).")
            if skipped:
                st.caption("Not saved (no laps found): " + ", ".join(skipped))


def corner_tooltip(c) -> str:
    """Map tooltip for a corner: entry, slowest and exit speeds, best run and average."""
    runs = ctimes[ctimes["corner"] == c.number] if not ctimes.empty else ctimes
    head = f"<b>Corner {c.number}</b> ({c.label})"
    if runs.empty:
        return head

    def spd(v: float) -> str:
        return f"{u.speed_from_kmh(v):.1f}"

    best = runs.loc[runs["time_s"].idxmin()]
    avg = runs[["entry_kmh", "min_kmh", "exit_kmh", "time_s"]].mean()
    return (
        f"{head}<br>"
        f"<b>Best</b> (lap {int(best['lap'])}, {best['time_s']:.2f}s): in {spd(best['entry_kmh'])}"
        f" · slowest {spd(best['min_kmh'])} · out {spd(best['exit_kmh'])} {u.speed}<br>"
        f"<b>Average</b> ({avg['time_s']:.2f}s): in {spd(avg['entry_kmh'])}"
        f" · slowest {spd(avg['min_kmh'])} · out {spd(avg['exit_kmh'])} {u.speed}"
    )


def corner_heatmap(times: pd.DataFrame) -> go.Figure:
    """Laps × corners, coloured per corner (green = your best, red = your worst),
    with every run's speeds in the hover."""
    nums = sorted(times["corner"].unique())
    lap_nos = sorted(times["lap"].unique())
    labels_ = {c.number: c.label for c in corners}
    t = times.pivot(index="lap", columns="corner", values="time_s").reindex(
        index=lap_nos, columns=nums
    )
    # Colour within each corner: 0 = that corner's best run, 1 = its worst.
    span = (t.max() - t.min()).replace(0, np.nan)
    z = ((t - t.min()) / span).fillna(0.0)
    hover = []
    for lap_no in lap_nos:
        row = []
        for n in nums:
            r = times[(times["lap"] == lap_no) & (times["corner"] == n)]
            if r.empty:
                row.append("No time on this lap")
                continue
            r = r.iloc[0]
            row.append(
                f"Lap {lap_no} · Corner {n} ({labels_.get(n, '')})<br>"
                f"{r['time_s']:.2f}s ({r['time_s'] - t[n].min():+.2f} vs best)<br>"
                f"In {u.speed_from_kmh(r['entry_kmh']):.1f} · slowest "
                f"{u.speed_from_kmh(r['min_kmh']):.1f} · out "
                f"{u.speed_from_kmh(r['exit_kmh']):.1f} {u.speed}"
            )
        hover.append(row)
    fig = go.Figure(
        go.Heatmap(
            z=z.to_numpy(),
            x=[f"C{n}" for n in nums],
            y=[f"Lap {n}" for n in lap_nos],
            text=t.map(lambda v: "" if pd.isna(v) else f"{v:.2f}").to_numpy(),
            texttemplate="%{text}",
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[[0, "#1a9641"], [0.5, "#ffffbf"], [1, "#d7191c"]],
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        height=max(240, 28 * len(lap_nos) + 60),
        margin=CHART_MARGIN,
        yaxis={"autorange": "reversed"},
        title="Time through each corner, by lap (seconds)",
    )
    return fig


marks = split_marks(df, clean, corners, gate_width) if corners else None
splits = split_times(df, clean, corners, gate_width) if corners else None
ideal = ideal_lap(splits) if splits is not None else None

# ---------------------------------------------------------------- summary
total = df["t"].iloc[-1]
st.title("Lap timing")
if DEMO:
    st.info(
        "**Demo:** 7 real motocross sessions recorded on a Garmin watch at the Bluff "
        "Creek riding area, Iowa. Pick a session in the sidebar, hover the charts, "
        "click the map, and try the Analysis buttons below the map. You can also "
        "drop in your own Garmin ride under **Add a file**."
    )
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Laps", len(laps), help="Clean laps, and laps flagged as stops or short")
if len(laps) and len(clean) < len(laps):
    c1.caption(f"{len(clean)} clean · {len(laps) - len(clean)} flagged")
c2.metric("Best lap", format_time(clean["time_s"].min()) if len(clean) else "—")
c3.metric("Average lap", format_time(clean["time_s"].mean()) if len(clean) else "—")
c4.metric(
    "Ideal lap",
    format_time(ideal) if ideal else "—",
    help="Your best time in every part of the track added up: a lap made only of "
    "pieces you've ridden. Shown as 'Fastest line' on the map.",
)
hours, rest = divmod(round(total), 3600)
mins, secs = divmod(rest, 60)
c5.metric(
    "Activity", f"{hours}:{mins:02d}:{secs:02d}" if hours else f"{mins}:{secs:02d}"
)
extras = [f"{u.long_from_m(df['dist'].iloc[-1]):.2f} {u.long}"]
if total_kcal:
    extras.append(f"{total_kcal:.0f} kcal")
if has_hr(df):
    extras.append(f"avg HR {df['heart_rate'].mean():.0f} bpm")
if ride_videos:
    extras.append(f"🎥 {len(ride_videos)} video{'s' if len(ride_videos) > 1 else ''}")
if extras:
    c5.caption(" · ".join(extras))

coach_box = st.container()

if laps.empty:
    st.warning(
        "No complete laps yet. Click the map on a spot you passed through at least twice "
        "(going the same way), or widen the line."
    )

if len(laps):
    pool = clean if len(clean) else laps
    best_lap = int(pool.loc[pool["time_s"].idxmin(), "lap"])
    chosen = st.multiselect(
        "Laps to compare",
        laps["lap"].tolist(),
        default=sorted({best_lap, int(pool["lap"].iloc[-1])}),
        format_func=lambda n: (
            f"Lap {n}"
            + ("" if laps.loc[laps["lap"] == n, "status"].iloc[0] == "clean" else " ⚠")
        ),
    )
else:
    chosen = []

# ---------------------------------------------------------------- coach
if len(clean):
    notes = coach(laps, clean, corners, ctimes, splits, u)
    with coach_box.expander("🧑‍🏫 Where you can improve", expanded=False):
        headline = [n for n in notes if n.kind == "summary"]
        chances = [n for n in notes if n.kind in ("corner", "straight")]
        rest = [n for n in notes if n.kind in ("trend", "tip")]
        for n in headline:
            st.markdown(f"**{n.title}.** {n.text}")
        if chances:
            st.markdown("**Biggest opportunities, most time first:**")
            for i, n in enumerate(chances, start=1):
                st.markdown(f"{i}. **{n.title}.** {n.text}")
                if n.details:
                    st.caption(" · ".join(n.details))
        for n in rest:
            st.markdown(f"**{n.title}.** {n.text}")

# ---------------------------------------------------------------- map
LAYER_LAPS, LAYER_SPEED, LAYER_ACCEL, LAYER_FAST = (
    "Laps",
    "Speed",
    "Braking & acceleration",
    "Fastest line",
)
left, right = st.columns([3, 2])
with left:
    layer = (
        st.segmented_control(
            "Map shows",
            [LAYER_LAPS, LAYER_SPEED, LAYER_ACCEL, LAYER_FAST],
            default=LAYER_LAPS,
            key="layer",
            help="Speed and braking colour one lap: the first in 'Laps to compare' "
            "(your best lap if none). Fastest line joins your quickest piece of each "
            "part of the track.",
        )
        or LAYER_LAPS
    )
    centre = [df["lat"].mean(), df["lon"].mean()]
    fmap = folium.Map(location=centre, zoom_start=16, tiles="OpenStreetMap")
    folium.PolyLine(
        df[["lat", "lon"]].to_numpy().tolist(),
        color="#888",
        weight=3,
        opacity=0.6,
        tooltip="Whole activity",
    ).add_to(fmap)
    legend = ""
    colour_lap_no = (
        chosen[0] if chosen else (int(ref_lap["lap"]) if ref_lap is not None else None)
    )
    if layer == LAYER_LAPS:
        for i, lap_no in enumerate(chosen):
            lap = laps[laps["lap"] == lap_no].iloc[0]
            folium.PolyLine(
                lap_points(df, lap)[["lat", "lon"]].to_numpy().tolist(),
                color=LAP_COLOURS[i % len(LAP_COLOURS)],
                weight=5,
                tooltip=f"Lap {lap_no}: {format_time(lap['time_s'])}",
            ).add_to(fmap)
    elif layer in (LAYER_SPEED, LAYER_ACCEL) and colour_lap_no is not None:
        pts = lap_points(df, laps[laps["lap"] == colour_lap_no].iloc[0])
        if len(pts) > 2:
            if layer == LAYER_SPEED:
                vals = u.speed_from_kmh(pts["speed_kmh"]).to_numpy()
                cmap = LinearColormap(
                    ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
                    vmin=float(vals.min()),
                    vmax=float(vals.max()),
                    caption=f"Speed on lap {colour_lap_no} ({u.speed})",
                )
                legend = "Blue = slow, red = fast."
            else:
                vals = pts["accel_g"].clip(-0.4, 0.4).to_numpy()
                cmap = LinearColormap(
                    ["#d7191c", "#f4a582", "#f7f7f7", "#a6dba0", "#1a9641"],
                    vmin=-0.4,
                    vmax=0.4,
                    caption=f"Braking (−) / acceleration (+) on lap {colour_lap_no}, g",
                )
                legend = (
                    "Red = braking, green = accelerating. From once-a-second speed, so "
                    "it shows where you brake and drive, not exact g-forces."
                )
            folium.ColorLine(
                pts[["lat", "lon"]].to_numpy().tolist(),
                colors=vals[:-1].tolist(),
                colormap=cmap,
                weight=6,
            ).add_to(fmap)
            cmap.add_to(fmap)
    elif layer == LAYER_FAST:
        if marks is not None and splits is not None:
            pieces = fastest_line(df, marks, splits)
            source_laps = sorted({p["lap"] for p in pieces})
            colour_for = {
                n: LAP_COLOURS[i % len(LAP_COLOURS)] for i, n in enumerate(source_laps)
            }
            for p in pieces:
                folium.PolyLine(
                    p["points"],
                    color=colour_for[p["lap"]],
                    weight=6,
                    tooltip=f"{p['segment']}: {p['time_s']:.2f}s on lap {p['lap']}",
                ).add_to(fmap)
            legend = (
                "Each colour is the lap that piece came from: "
                + ", ".join(f"lap {n}" for n in source_laps)
                + ". Hover a piece for its time."
            )
        else:
            legend = "The fastest line needs corners, so at least one clean lap."
    if passes is not None and len(passes):
        best_pass = passes.loc[passes["time_s"].idxmin()]
        folium.PolyLine(
            lap_points(df, best_pass)[["lat", "lon"]].to_numpy().tolist(),
            color="#9b30ff",
            weight=5,
            dash_array="8 6",
            tooltip=f"Best section pass: {format_time(best_pass['time_s'])}",
        ).add_to(fmap)
    folium.PolyLine(
        gate_latlon(df, gate), color="red", weight=7, tooltip="Start/finish line"
    ).add_to(fmap)
    for sec_gate, colour, label in (
        (sec_start_gate, "#00b050", "Section start"),
        (sec_end_gate, "#9b30ff", "Section end"),
        (holeshot_gate, "#ffd400", "Holeshot line"),
    ):
        if sec_gate is not None:
            folium.PolyLine(
                gate_latlon(df, sec_gate), color=colour, weight=7, tooltip=label
            ).add_to(fmap)
    for c in corners:
        corner_marker(c.number, "#ff8c00", corner_tooltip(c), c.lat, c.lon).add_to(fmap)
    # The point pinned on the Lap comparison chart, shown on the first chosen lap.
    pin_m = st.session_state.get("pin_m")
    if pin_m is not None and chosen:
        p = lap_points(df, laps[laps["lap"] == chosen[0]].iloc[0])
        if len(p) > 1 and pin_m <= p["lap_dist"].max():
            folium.CircleMarker(
                [
                    float(np.interp(pin_m, p["lap_dist"], p["lat"])),
                    float(np.interp(pin_m, p["lap_dist"], p["lon"])),
                ],
                radius=9,
                color="#fff",
                weight=3,
                fill=True,
                fill_color="#e6007e",
                fill_opacity=1,
                tooltip=f"Pinned: {u.short_from_m(pin_m):.0f} {u.short} into lap {chosen[0]}",
            ).add_to(fmap)
    fmap.fit_bounds(
        [[df["lat"].min(), df["lon"].min()], [df["lat"].max(), df["lon"].max()]]
    )
    result = st_folium(
        fmap,
        height=520,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="map",
    )
    click = result.get("last_clicked") if result else None
    if click and click != st.session_state.last_click:
        st.session_state.last_click = click
        idx = nearest_index(df, click["lat"], click["lng"])
        if click_target == CLICK_SEC_START:
            st.session_state.sec_start = idx
        elif click_target == CLICK_SEC_END:
            st.session_state.sec_end = idx
        elif click_target == CLICK_HOLESHOT:
            st.session_state.holeshot = idx
        else:
            st.session_state.gate_idx = idx
        st.rerun()
    st.caption(
        (legend + " · " if legend else "")
        + "Red = start/finish · green/purple = section start/end · orange numbers = corners"
    )

# ---------------------------------------------------------------- lap table
with right:
    if len(laps):
        status_label = {"clean": "", "slow": "⚠ stop / slow", "short": "⚠ short"}
        table = {
            "Lap": laps["lap"],
            "Time": laps["time_s"].map(format_time),
            "Gap": [
                "best" if gap == 0 and status == "clean" else f"{gap:+.1f}s"
                for gap, status in zip(
                    laps["gap_to_best_s"], laps["status"], strict=True
                )
            ],
            "Note": laps["status"].map(status_label),
            f"Distance ({u.short})": u.short_from_m(laps["distance_m"])
            .round(0)
            .astype(int),
            f"Avg {u.speed}": u.speed_from_kmh(laps["avg_kmh"]).round(1),
            f"Max {u.speed}": u.speed_from_kmh(laps["max_kmh"]).round(1),
        }
        if "avg_hr" in body:
            table["Avg HR"] = body["avg_hr"].round(0)
        if "kcal" in body:
            table["kcal (est.)"] = body["kcal"].round(1)
        if use_gopro:

            def lap_source(row) -> str:
                share = gopro_share(df, row.start_s, row.end_s)
                if share >= 0.9:
                    return "🎥 10 Hz"
                return "⌚ 1 Hz" if share <= 0.1 else f"mixed ({share:.0%} 🎥)"

            table["GPS"] = [lap_source(r) for r in laps.itertuples()]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        bars = px.bar(
            laps, x="lap", y="time_s", labels={"lap": "Lap", "time_s": "Seconds"}
        )
        bars.update_traces(
            marker_color=[
                "#bbbbbb"
                if status != "clean"
                else ("#2ca02c" if gap == 0 else "#1f77b4")
                for gap, status in zip(
                    laps["gap_to_best_s"], laps["status"], strict=True
                )
            ]
        )
        if len(clean):
            # Keep one long pit stop from squashing the real laps flat.
            bars.update_yaxes(range=[0, clean["time_s"].max() * 1.3])
        st.caption("Green = best lap · grey = flagged (not counted)")
        bars.update_layout(height=240, margin={"l": 0, "r": 0, "t": 10, "b": 0})
        st.plotly_chart(bars, width="stretch")
        st.download_button(
            "Download laps as CSV",
            laps.join(body.drop(columns=["start_s"], errors="ignore")).to_csv(
                index=False
            ),
            file_name="laps.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------- section
if passes is not None:
    st.subheader("Section passes")
    if passes.empty:
        st.info(
            "No passes from the green line to the purple line yet. Check the lines are "
            "where you entered and left the section (they count in the direction you "
            "were riding at that spot)."
        )
    else:
        s1, s2, s3 = st.columns(3)
        s1.metric("Passes", len(passes))
        s2.metric("Best pass", format_time(passes["time_s"].min()))
        s3.metric("Average pass", format_time(passes["time_s"].mean()))
        st.dataframe(
            pd.DataFrame(
                {
                    "Pass": passes["pass"],
                    "Started at": passes["start_s"].map(format_time),
                    "Time": passes["time_s"].map(format_time),
                    "Gap": passes["gap_to_best_s"].map(
                        lambda g: "best" if g == 0 else f"{g:+.1f}s"
                    ),
                    f"Distance ({u.short})": u.short_from_m(passes["distance_m"])
                    .round(0)
                    .astype(int),
                    f"Avg {u.speed}": u.speed_from_kmh(passes["avg_kmh"]).round(1),
                    f"Max {u.speed}": u.speed_from_kmh(passes["max_kmh"]).round(1),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download section passes as CSV",
            passes.to_csv(index=False),
            file_name="section_passes.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------- views
# A selector rather than st.tabs: only the chosen view is built, which keeps the
# app quick and lets maps size themselves (a map drawn in a hidden tab has no
# size, so it can't zoom to fit).
# Clicking the selected button again would deselect it (None): stay on that view.
# No diary or local video files in the public demo.
SHOWN_VIEWS = [v for v in VIEWS if not (DEMO and v == V_FOOD)]  # no diary in demo
picked = st.segmented_control("Analysis", SHOWN_VIEWS, default=V_COMPARE, key="view")
view = picked or st.session_state.get("last_view", V_COMPARE)
st.session_state.last_view = view


def crosshair(fig: go.Figure) -> go.Figure:
    """Hover anywhere: a vertical line across the chart and one tooltip listing
    every series at that point."""
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikedash="solid",
        spikecolor="#999",
    )
    return fig


def apex_positions(ref_pts: pd.DataFrame) -> list[float]:
    """Where each corner falls along a lap, in display units."""
    out = []
    for c in corners:
        here = np.argmin(
            np.hypot(
                ref_pts["x"] - df["x"][c.apex_idx], ref_pts["y"] - df["y"][c.apex_idx]
            )
        )
        out.append(float(u.short_from_m(ref_pts["lap_dist"].iloc[here])))
    return out


def where_on_lap(at_m: float, ref_pts: pd.DataFrame) -> str:
    """Describe a distance into the lap in terms of the corners."""
    if not corners:
        return ""

    def dist_of(idx: int) -> float:
        k = np.argmin(
            np.hypot(ref_pts["x"] - df["x"][idx], ref_pts["y"] - df["y"][idx])
        )
        return float(ref_pts["lap_dist"].iloc[k])

    spans = [(c, dist_of(c.entry_idx), dist_of(c.exit_idx)) for c in corners]
    for c, a, b in spans:
        if a <= at_m <= b:
            return f"in corner {c.number} ({c.label})"
    ahead = [(a - at_m, c) for c, a, _ in spans if a > at_m]
    if ahead:
        gap, c = min(ahead, key=lambda t: t[0])
        return (
            f"{u.short_from_m(gap):.0f} {u.short} before corner {c.number} ({c.label})"
        )
    return "after the last corner, heading to the line"


# ---------------------------------------------------------------- lap comparison
if view == V_COMPARE:
    if not chosen:
        st.info("Pick laps in 'Laps to compare' above.")
    else:
        ref_no = chosen[0]
        ref = lap_points(df, laps[laps["lap"] == ref_no].iloc[0])
        # Every lap sampled at the same distances, so one vertical line reads them all.
        step = 2.0
        longest = max(
            lap_points(df, laps[laps["lap"] == n].iloc[0])["lap_dist"].max()
            for n in chosen
        )
        grid_m = np.arange(0.0, longest, step)
        on_grid = {
            n: lap_on_grid(df, laps[laps["lap"] == n].iloc[0], grid_m) for n in chosen
        }
        ref_t = on_grid[ref_no]["lap_t"].to_numpy()
        x = u.short_from_m(grid_m)
        pin_m = st.session_state.get("pin_m")
        corner_x = apex_positions(ref)
        if "pin_key" not in st.session_state:
            st.session_state.pin_key = 0

        # One chart per measure, each with its own hover line.
        def lap_chart(title: str, y_title: str, series) -> go.Figure:
            fig = go.Figure()
            for i, n in enumerate(chosen):
                y, extra = series(on_grid[n])
                fig.add_scatter(
                    x=x,
                    y=y,
                    name=f"Lap {n}",
                    line={"color": LAP_COLOURS[i % len(LAP_COLOURS)]},
                    **extra(n),
                )
            vlines(fig, corner_x)
            if pin_m is not None:
                fig.add_shape(
                    type="line",
                    x0=float(u.short_from_m(pin_m)),
                    x1=float(u.short_from_m(pin_m)),
                    yref="paper",
                    y0=0,
                    y1=1,
                    line={"color": "#e6007e", "width": 2},
                )
            fig.update_layout(
                title=title,
                height=280,
                margin=CHART_MARGIN,
                xaxis_title=f"Distance into lap ({u.short})",
                yaxis_title=y_title,
                legend={"orientation": "h", "y": 1.12},
            )
            return crosshair(fig)

        def speed_series(g):
            when = [format_time(t) if not np.isnan(t) else "" for t in g["lap_t"]]
            return u.speed_from_kmh(g["speed_kmh"]), lambda n: {
                "customdata": np.column_stack([when, g["accel_g"].round(2)]),
                "hovertemplate": f"Lap {n}: %{{y:.1f}} {u.speed} · %{{customdata[0]}} "
                "into lap · %{customdata[1]:+.2f} g<extra></extra>",
            }

        def gap_series(g):
            return g["lap_t"].to_numpy() - ref_t, lambda n: {
                "hovertemplate": f"Lap {n}: %{{y:+.2f}}s vs lap {ref_no}<extra></extra>"
            }

        def hr_series(g):
            return g["heart_rate"], lambda n: {
                "hovertemplate": f"Lap {n}: %{{y:.0f}} bpm<extra></extra>"
            }

        charts = [
            ("speed", lap_chart("Speed", f"Speed ({u.speed})", speed_series)),
            (
                "gap",
                lap_chart(
                    f"Time gap vs lap {ref_no}", "Seconds (+ behind)", gap_series
                ),
            ),
        ]
        if has_hr(df):
            charts.append(("hr", lap_chart("Heart rate", "bpm", hr_series)))
        for name, fig in charts:
            event = st.plotly_chart(
                fig,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key=f"compare_{name}_{st.session_state.pin_key}",
            )
            points = event.get("selection", {}).get("points", []) if event else []
            clicked = float(points[0]["x"]) if points else None
            # Act only on a new click in *this* chart, so charts don't fight over the pin.
            seen = f"seen_{name}_{st.session_state.pin_key}"
            if clicked != st.session_state.get(seen):
                st.session_state[seen] = clicked
                if clicked is not None:
                    st.session_state.pin_m = float(u.m_from_short(clicked))
                    st.rerun()
        st.caption(
            "Hover a chart for a vertical line with every lap's value at that point. "
            "**Click to pin it**: the pink line appears on all three charts, the "
            "details stay below, and the spot is marked on the map in pink. Orange "
            "dotted lines are corners."
        )
        if pin_m is not None:
            st.markdown(
                f"**📍 Pinned at {u.short_from_m(pin_m):.0f} {u.short} into the lap** · "
                f"{where_on_lap(pin_m, ref)}"
            )
            k = min(round(pin_m / step), len(grid_m) - 1)
            pinned = []
            for n in chosen:
                g = on_grid[n].iloc[k]
                pinned.append(
                    {
                        "Lap": n,
                        "Time into lap": format_time(g["lap_t"])
                        if not np.isnan(g["lap_t"])
                        else "—",
                        f"Gap to lap {ref_no}": f"{g['lap_t'] - ref_t[k]:+.2f}s"
                        if not np.isnan(g["lap_t"])
                        else "—",
                        f"Speed {u.speed}": round(
                            float(u.speed_from_kmh(g["speed_kmh"])), 1
                        ),
                        "g (+ drive / − brake)": round(float(g["accel_g"]), 2),
                        **(
                            {
                                "Heart rate": None
                                if np.isnan(g["heart_rate"])
                                else int(g["heart_rate"])
                            }
                            if has_hr(df)
                            else {}
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(pinned), hide_index=True, width="stretch")
            if st.button("Clear pin"):
                st.session_state.pin_m = None
                st.session_state.pin_key += (
                    1  # fresh chart, so the old click is forgotten
                )
                st.rerun()


# ---------------------------------------------------------------- video
@st.cache_resource
def video_server() -> VideoServer:
    """One local streaming server for the whole app (127.0.0.1 only)."""
    return VideoServer()


@st.cache_data(show_spinner="Listening to the engine for gear changes…")
def video_gears(path: str, mtime: float, _info: VideoInfo) -> pd.DataFrame | None:
    """Gear through the video, from the engine sound (None if it can't be heard).
    A published demo clip carries the engine speed in its telemetry; a local
    video's sound is decoded with ffmpeg once and cached on disk."""
    engine = _info.engine
    if engine.empty:
        if _info.url or not ffmpeg_available():
            return None
        engine = engine_for_video(_info.path)
        if engine is None or engine.empty:
            return None
    return gear_track(engine, _info.gps, find_airtime(_info))


if view == V_VIDEO:
    with (
        st.container()
        if DEMO
        else st.expander("Where to look for videos", expanded=not ride_videos)
    ):
        if DEMO:
            st.caption(
                "Demo: GoPro HERO13 footage of 12 laps (session 4), synced to the "
                "watch by GPS time. The clip streams from GitHub; give it a moment to "
                "start."
            )
            folders_text = ""
        else:
            folders_text = st.text_area(
                "Video folders (one per line)",
                value="\n".join(
                    str(p)
                    for p in (
                        st.session_state.get("video_folders") or default_video_folders()
                    )
                ),
                help="GoPro .MP4 files in these folders (and one level of subfolders) "
                "are checked. Only each file's index and GPS data are read, so even "
                "big files are quick. Nothing is copied or uploaded.",
            )
            if st.button("Use these folders"):
                st.session_state.video_folders = [
                    Path(line.strip())
                    for line in folders_text.splitlines()
                    if line.strip()
                ]
                st.rerun()
    if not ride_videos:
        st.info(
            "No GoPro videos of this ride found. Videos are matched by the GPS clock "
            "GoPro cameras record inside the file, so they need to be original GoPro "
            "files (or exports that kept the GPS data), in one of the folders above."
        )
    else:

        def video_label(i: int) -> str:
            info, secs = ride_videos[i]
            return (
                f"{info.title or info.path.name} · {info.duration_s / 60:.1f} min · "
                f"{secs / 60:.1f} min of this ride"
            )

        pick = st.selectbox(
            "Video", range(len(ride_videos)), format_func=video_label, key="video_pick"
        )
        info, _ = ride_videos[pick]
        stat = info.path.stat()
        lag, spread = video_alignment(
            str(info.path), stat.st_mtime, raw_file_id, info, watch_df
        )
        if spread <= 12:
            st.caption(
                f"✓ Synced: the camera and your watch agree to within {spread:.0f} m "
                f"once the watch's GPS delay ({lag:+.2f} s) is allowed for, so this was "
                "filmed on your bike."
            )
        else:
            st.warning(
                f"This video overlaps the ride in time, but its GPS is about {spread:.0f} m "
                "from your watch's, so it was probably filmed on another bike. The "
                "overlay shows *your* laps and speed."
            )
        try:
            temp_c = ride_temperature(df)  # weather history at the track (cached)
        except (OSError, ValueError):
            temp_c = None
        gears_seen = video_gears(str(info.path), stat.st_mtime, info)
        timeline = build_timeline(
            df, laps, ctimes, corners, info, lag, u, temp_c, gears_seen
        )
        first = next((c["t"] for c in timeline["chapters"]), 0.0)
        components.html(
            player_html(
                info.url or video_server().url_for(info.path), timeline, start_t=first
            ),
            height=800,
            scrolling=True,
        )
        on_video = len(timeline["chapters"])
        st.caption(
            f"{on_video} of your {len(laps)} laps are on this video. Click a lap to play "
            "from its start, or a corner button (C1, C2…) to play that corner on that "
            "lap with a 2-second run-up; hover a corner button for its time and speeds."
            + (
                f" The gear (bottom right) is worked out from the engine sound and "
                f"speed for a {GEAR_BIKE.name}. In the air, with the clutch in, or "
                "when the engine can't be heard, it shows the last gear heard, dimmed."
                if gears_seen is not None
                else ""
            )
            + (
                ""
                if DEMO
                else " The video streams from your own computer and isn't copied anywhere."
            )
        )


# ---------------------------------------------------------------- jumps & airtime
@st.cache_data(show_spinner="Finding airtime in the GoPro data…")
def video_airtime(path: str, mtime: float, _info: VideoInfo) -> pd.DataFrame:
    return find_airtime(_info)


def ride_jumps() -> tuple[pd.DataFrame, pd.DataFrame, set, dict]:
    """Jumps on this ride from its synced GoPro video(s): (jumps, per-lap
    airtimes, filmed lap numbers, {jump: shape}). Shared by the Jumps and Track
    profile views."""
    placed_all, filmed = [], set()
    for k, (info, lag) in enumerate(synced):
        airs = video_airtime(str(info.path), info.path.stat().st_mtime, info)
        placed_all.append(place_jumps(airs, info, df, lag, laps).assign(video_idx=k))
        for r in laps.itertuples():
            ends = ride_to_video(np.array([r.start_s, r.end_s]), info, df, lag)
            if not np.isnan(ends).any():
                filmed.add(int(r.lap))
    placed = pd.concat(placed_all, ignore_index=True) if placed_all else pd.DataFrame()
    jumps, per = group_jumps(placed, len(filmed))
    shapes = {}
    for j in jumps.itertuples() if not jumps.empty else []:
        runs = per[per["jump"] == j.jump]
        k = int(runs["video_idx"].mode().iloc[0])  # the video with most runs of it
        shapes[int(j.jump)] = jump_shape(synced[k][0], runs[runs["video_idx"] == k])
    return jumps, per, filmed, shapes


if view == V_JUMPS:
    if not synced:
        st.info(
            "Airtime needs a GoPro that was on your bike during this ride: its "
            "accelerometer (about 200 readings a second) shows exactly when you leave "
            "the ground and land. Your watch alone can't measure it."
        )
    else:
        jumps, per_lap, filmed_laps, _shapes = ride_jumps()
        if jumps.empty:
            st.info("No regular jumps found on the filmed laps of this ride.")
        else:
            st.subheader(f"{len(jumps)} jumps on {len(filmed_laps)} filmed laps")
            biggest = jumps.loc[jumps["best_air_s"].idxmax()]
            hardest = jumps.loc[jumps["avg_landing_g"].idxmax()]
            j1, j2, j3 = st.columns(3)
            j1.metric(
                "Biggest air",
                f"{biggest['best_air_s']:.2f}s",
                f"Jump {int(biggest['jump'])}",
                delta_color="off",
            )
            per_lap_air = per_lap.groupby("lap")["air_s"].sum()
            j2.metric(
                "Air per lap",
                f"{per_lap_air.mean():.1f}s",
                help="Total time in the air on a lap, averaged over the filmed laps.",
            )
            j3.metric(
                "Hardest landings",
                f"{hardest['avg_landing_g']:.1f} g",
                f"Jump {int(hardest['jump'])}",
                delta_color="off",
                help="Average peak force on landing (1 g = standing still).",
            )

            a, b = st.columns([3, 2])
            with a:
                jm = folium.Map(
                    location=[jumps["lat"].mean(), jumps["lon"].mean()],
                    zoom_start=17,
                    tiles="OpenStreetMap",
                )
                if ref_lap is not None:
                    folium.PolyLine(
                        lap_points(df, ref_lap)[["lat", "lon"]].to_numpy().tolist(),
                        color="#888",
                        weight=3,
                    ).add_to(jm)
                for j in jumps.itertuples():
                    corner_marker(
                        j.jump,
                        "#1f77b4",
                        f"<b>Jump {j.jump}</b><br>air: best {j.best_air_s:.2f}s, "
                        f"avg {j.avg_air_s:.2f}s<br>takeoff ~"
                        f"{u.speed_from_kmh(j.avg_takeoff_kmh):.0f} {u.speed} · landing "
                        f"{j.avg_landing_g:.1f} g<br>jumped on {j.times} of "
                        f"{len(filmed_laps)} laps",
                        j.lat,
                        j.lon,
                    ).add_to(jm)
                jm.fit_bounds(
                    [
                        [jumps["lat"].min(), jumps["lon"].min()],
                        [jumps["lat"].max(), jumps["lon"].max()],
                    ]
                )
                st_folium(
                    jm,
                    height=380,
                    use_container_width=True,
                    returned_objects=[],
                    key="jm",
                )
            with b:
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Jump": jumps["jump"],
                            f"Into lap ({u.short})": u.short_from_m(jumps["lap_dist"])
                            .round(0)
                            .astype(int),
                            "Best air": jumps["best_air_s"].map(lambda s: f"{s:.2f}s"),
                            "Avg air": jumps["avg_air_s"].map(lambda s: f"{s:.2f}s"),
                            f"Takeoff {u.speed}": u.speed_from_kmh(
                                jumps["avg_takeoff_kmh"]
                            ).round(0),
                            "Landing g": jumps["avg_landing_g"].round(1),
                            "Laps": jumps["times"],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )

            grid = per_lap.pivot_table(
                index="lap", columns="jump", values="air_s", aggfunc="max"
            )
            land = per_lap.pivot_table(
                index="lap", columns="jump", values="landing_g", aggfunc="max"
            ).reindex_like(grid)
            take = per_lap.pivot_table(
                index="lap", columns="jump", values="takeoff_kmh", aggfunc="max"
            ).reindex_like(grid)
            hover = [
                [
                    "Not jumped (or not filmed)"
                    if pd.isna(grid.iloc[i, k])
                    else f"Lap {grid.index[i]} · Jump {grid.columns[k]}<br>"
                    f"air {grid.iloc[i, k]:.2f}s · takeoff "
                    f"{u.speed_from_kmh(take.iloc[i, k]):.0f} {u.speed}<br>"
                    f"landing {land.iloc[i, k]:.1f} g"
                    for k in range(grid.shape[1])
                ]
                for i in range(grid.shape[0])
            ]
            hm = go.Figure(
                go.Heatmap(
                    z=grid.to_numpy(),
                    x=[f"J{c}" for c in grid.columns],
                    y=[f"Lap {i}" for i in grid.index],
                    text=grid.map(
                        lambda v: "" if pd.isna(v) else f"{v:.2f}"
                    ).to_numpy(),
                    texttemplate="%{text}",
                    customdata=hover,
                    hovertemplate="%{customdata}<extra></extra>",
                    colorscale="Blues",
                    showscale=False,
                    xgap=2,
                    ygap=2,
                )
            )
            hm.update_layout(
                title="Airtime by lap and jump (seconds, darker = more air)",
                height=max(240, 28 * len(grid) + 60),
                margin=CHART_MARGIN,
                yaxis={"autorange": "reversed"},
            )
            st.plotly_chart(hm, width="stretch")

            # Does more air cost or save time? (Too much air often means floating
            # instead of driving through; too little can mean scrubbing speed.)
            lap_air = (
                per_lap_air.rename("air")
                .to_frame()
                .join(laps.set_index("lap")[["time_s", "status"]])
            )
            lap_air = lap_air[lap_air["status"] == "clean"]
            if len(lap_air) >= 5 and lap_air["air"].std() > 0:
                r = float(lap_air["air"].corr(lap_air["time_s"]))
                slope = float(np.polyfit(lap_air["air"], lap_air["time_s"], 1)[0])
                if r >= 0.4:
                    st.markdown(
                        f"**More air cost you time:** laps with more total airtime were "
                        f"slower (about {slope:+.1f}s of lap time per extra second in the "
                        "air). Try staying lower over the jumps and getting back on the "
                        "throttle sooner."
                    )
                elif r <= -0.4:
                    st.markdown(
                        f"**More air paid off:** laps with more total airtime were faster "
                        f"(about {abs(slope):.1f}s quicker per extra second in the air), "
                        "probably from carrying more speed over the jumps."
                    )
                else:
                    st.caption(
                        "No clear link between airtime and lap time this session."
                    )
            st.caption(
                "Airtime is measured from the GoPro's accelerometer: you're in the air "
                "while total acceleration is below 0.35 g, and the landing is the spike "
                "after. Small bumps under 0.2 s aren't counted, and jumps are only listed "
                "if you hit them on at least a third of the filmed laps."
            )


# ---------------------------------------------------------------- track profile
JUMP_ICON = {
    "Tabletop": "T",
    "Double": "D",
    "Triple": "3",
    "Step-up": "↑",
    "Step-down": "↓",
    "Single / kicker": "S",
    "Roller / crest": "R",
    "Not sure": "?",
}


def saved_jump_type(track: dict | None, lap_dist_m: float) -> str | None:
    """The rider's own call for the jump nearest this spot (within 15 m), if any."""
    best = None
    for item in (track or {}).get("jump_types", []):
        gap = abs(item["lap_dist_m"] - lap_dist_m)
        if gap <= 15 and (best is None or gap < best[0]):
            best = (gap, item["type"])
    return best[1] if best else None


if view == V_PROFILE:
    st.subheader("Track profile")
    if ref_lap is None:
        st.info("The track profile needs at least one clean lap.")
    else:
        track = st.session_state.get("track")
        ref_pts = lap_points(df, ref_lap)

        def lap_dist_of(idx: int) -> float:
            k = np.argmin(
                np.hypot(ref_pts["x"] - df["x"][idx], ref_pts["y"] - df["y"][idx])
            )
            return float(ref_pts["lap_dist"].iloc[k])

        features = []  # one row per corner / jump, in lap order
        if corners and not ctimes.empty:
            summ = corner_summary(ctimes).set_index("corner")
            for c in corners:
                s = summ.loc[c.number] if c.number in summ.index else None
                features.append(
                    {
                        "at_m": lap_dist_of(c.apex_idx),
                        "name": f"C{c.number}",
                        "what": f"Corner · {c.label}",
                        "numbers": (
                            f"best {s['best_s']:.2f}s, avg {s['avg_s']:.2f}s · slowest "
                            f"{u.speed_from_kmh(s['avg_min_kmh']):.0f} {u.speed} avg"
                        )
                        if s is not None
                        else "",
                        "lat": c.lat,
                        "lon": c.lon,
                        "kind": "corner",
                    }
                )
        jump_rows = []
        if synced:
            jumps, _per, filmed_laps, shapes = ride_jumps()
            for j in jumps.itertuples() if not jumps.empty else []:
                shape = shapes.get(int(j.jump), {})
                suggested, why = suggest_type(
                    shape,
                    j.avg_air_s,
                    length=lambda m: f"{u.short_from_m(m):.1f} {u.short}",
                )
                mine = saved_jump_type(track, j.lap_dist)
                jtype = mine or suggested
                jump_rows.append(
                    {
                        "jump": int(j.jump),
                        "at_m": float(j.lap_dist),
                        "suggested": suggested,
                        "why": why,
                        "type": jtype,
                        "yours": mine is not None,
                    }
                )
                dh = shape.get("landing_dh_m")
                features.append(
                    {
                        "at_m": float(j.lap_dist),
                        "name": f"J{j.jump}",
                        "what": f"Jump · {jtype}" + ("" if mine else " (suggested)"),
                        "numbers": (
                            f"air {j.avg_air_s:.2f}s avg, {j.best_air_s:.2f}s best · "
                            f"take-off {u.speed_from_kmh(j.avg_takeoff_kmh):.0f} {u.speed}"
                            f" · landing {j.avg_landing_g:.1f} g"
                            + (
                                f" · lands {u.short_from_m(abs(dh)):.0f} {u.short} "
                                f"{'higher' if dh > 0 else 'lower'}"
                                if dh is not None and abs(dh) >= 0.3
                                else ""
                            )
                        ),
                        "lat": float(j.lat),
                        "lon": float(j.lon),
                        "kind": "jump",
                        "icon": JUMP_ICON.get(jtype, "?"),
                    }
                )
        features.sort(key=lambda f: f["at_m"])
        lap_len = float(ref_pts["lap_dist"].iloc[-1])
        p1, p2, p3 = st.columns(3)
        p1.metric("Lap length", f"{u.short_from_m(lap_len):,.0f} {u.short}")
        p2.metric("Corners", len(corners))
        p3.metric(
            "Jumps",
            len(jump_rows) if synced else "—",
            help="Found from a GoPro on your bike (its accelerometer). "
            "Without video, jumps can't be detected.",
        )

        a, b = st.columns([3, 2])
        with a:
            pm = folium.Map(
                location=[ref_pts["lat"].mean(), ref_pts["lon"].mean()],
                zoom_start=17,
                tiles="OpenStreetMap",
            )
            folium.PolyLine(
                ref_pts[["lat", "lon"]].to_numpy().tolist(), color="#555", weight=4
            ).add_to(pm)
            folium.PolyLine(
                gate_latlon(df, gate),
                color="red",
                weight=7,
                tooltip="Start/finish line",
            ).add_to(pm)
            for f in features:
                corner_marker(
                    f["name"][1:] if f["kind"] == "corner" else f["icon"],
                    "#ff8c00" if f["kind"] == "corner" else "#1f77b4",
                    f"<b>{f['name']}</b> {f['what']}<br>{f['numbers']}",
                    f["lat"],
                    f["lon"],
                ).add_to(pm)
            pm.fit_bounds(
                [
                    [ref_pts["lat"].min(), ref_pts["lon"].min()],
                    [ref_pts["lat"].max(), ref_pts["lon"].max()],
                ]
            )
            st_folium(
                pm, height=420, use_container_width=True, returned_objects=[], key="pm"
            )
            st.caption(
                "Orange = corners (numbered), blue = jumps: T tabletop, D double, "
                "↑ step-up, ↓ step-down, R roller, S single. Hover for details."
            )
        with b:
            st.dataframe(
                pd.DataFrame(
                    {
                        f"Into lap ({u.short})": [
                            round(float(u.short_from_m(f["at_m"]))) for f in features
                        ],
                        "": [f["name"] for f in features],
                        "What": [f["what"] for f in features],
                        "Numbers": [f["numbers"] for f in features],
                    }
                ),
                hide_index=True,
                width="stretch",
                height=420,
            )

        if has_altitude(df) and len(clean) >= 2:
            tp = track_profile(df, clean, ref_lap)
            ef = go.Figure()
            ef.add_scatter(
                x=u.short_from_m(tp["lap_dist"]),
                y=u.short_from_m(tp["alt_m"] - tp["alt_m"].min()),
                fill="tozeroy",
                line={"color": "#888"},
                name="Track height",
                hovertemplate=f"%{{x:.0f}} {u.short} into lap: %{{y:.1f}} {u.short} "
                "up<extra></extra>",
            )
            ef.update_layout(
                title="Height around the lap (from the watch, averaged over your laps)",
                xaxis_title=f"Distance into lap ({u.short})",
                yaxis_title=f"Height ({u.short})",
                height=300,
                margin=CHART_MARGIN,
                showlegend=False,
                shapes=[
                    {
                        "type": "line",
                        "x0": float(u.short_from_m(f["at_m"])),
                        "x1": float(u.short_from_m(f["at_m"])),
                        "yref": "paper",
                        "y0": 0,
                        "y1": 1,
                        "line": {
                            "color": "#ff8c00" if f["kind"] == "corner" else "#1f77b4",
                            "dash": "dot",
                            "width": 1,
                        },
                    }
                    for f in features
                ],
                annotations=[
                    {
                        "x": float(u.short_from_m(f["at_m"])),
                        "y": 1,
                        "yref": "paper",
                        "text": f["name"],
                        "showarrow": False,
                        "yanchor": "bottom",
                        "font": {
                            "color": "#ff8c00" if f["kind"] == "corner" else "#1f77b4"
                        },
                    }
                    for f in features
                ],
            )
            st.plotly_chart(crosshair(ef), width="stretch")

        if jump_rows:
            st.markdown("**Jump types**")
            st.caption(
                "Suggested from each jump's shape, measured by the GoPro's GPS height "
                "averaged over your laps: the face, and where you land compared with "
                "the lip (higher = step-up, lower = step-down). A tabletop and a "
                "double both land about level with the lip, so those are suggested "
                "as tabletop: correct any that are wrong."
            )
            table = pd.DataFrame(
                {
                    "Jump": [f"J{r['jump']}" for r in jump_rows],
                    f"Into lap ({u.short})": [
                        round(float(u.short_from_m(r["at_m"]))) for r in jump_rows
                    ],
                    "Suggested": [r["suggested"] for r in jump_rows],
                    "Why": [r["why"] for r in jump_rows],
                    "Type": [r["type"] for r in jump_rows],
                }
            )
            if DEMO or not track:
                st.dataframe(table, hide_index=True, width="stretch")
                if not DEMO:
                    st.caption(
                        "Save this track (sidebar) to record your own jump types."
                    )
            else:
                edited = st.data_editor(
                    table,
                    hide_index=True,
                    width="stretch",
                    disabled=["Jump", f"Into lap ({u.short})", "Suggested", "Why"],
                    column_config={
                        "Type": st.column_config.SelectboxColumn(
                            "Your call", options=JUMP_TYPES, required=True
                        )
                    },
                    key=f"jump_types_{file_id}",
                )
                if st.button("💾 Save jump types to this track"):
                    track = dict(track)
                    track["jump_types"] = [
                        {"lap_dist_m": round(r["at_m"], 1), "type": t}
                        for r, t in zip(jump_rows, edited["Type"], strict=True)
                    ]
                    save_track(track)
                    st.session_state.track = track
                    st.success(
                        f"Saved jump types for {track['name']}: they'll be used on "
                        "every ride at this track."
                    )
                    st.rerun()


# ---------------------------------------------------------------- compare days
def biggest_difference(gap: np.ndarray, grid_m: np.ndarray, window: int = 25):
    """Where along the lap the gap between two laps changes most over ~50 m.

    Returns (start index, end index, seconds gained (-) or lost (+)) or None.
    """
    if np.sum(~np.isnan(gap)) <= 2 * window:
        return None
    change = gap[window:] - gap[:-window]
    if not np.isfinite(change).any():
        return None
    k = int(np.nanargmax(np.abs(change)))
    return k, k + window, float(change[k])


if view == V_DAYS:
    track = st.session_state.get("track")
    if not track:
        st.info(
            "Comparing days works on a saved track, so laps from every session are "
            "timed from the same start/finish line. Save this track in the sidebar "
            "(🏁 Track), then come back here."
        )
    else:
        all_laps = track_laps(
            list_activities(ACTIVITIES_DIR),
            track,
            load=lambda p: prepare_file(str(p), p.stat().st_mtime),
            date_of=activity_date,
        )
        if not all_laps:
            st.info("No clean laps found at this track in your rides yet.")
        else:
            by_key = {f"{x['file']}|{x['lap']}": x for x in all_laps}
            fastest = min(all_laps, key=lambda x: x["time_s"])

            def lap_label(key: str) -> str:
                x = by_key[key]
                tags = []
                if x is fastest:
                    tags.append("🏆 all-time best")
                elif x["session_best"]:
                    tags.append("★ session best")
                if x["file"] == name:
                    tags.append("this ride")
                extra = f"  ({', '.join(tags)})" if tags else ""
                return f"{x['session']} · lap {x['lap']} · {format_time(x['time_s'])}{extra}"

            # Default: this ride's best, the all-time best, and the latest other
            # session's best, so you see today against your record and last time.
            here = [x for x in all_laps if x["file"] == name]
            others = [x for x in all_laps if x["file"] != name]
            defaults = []
            if here:
                defaults.append(min(here, key=lambda x: x["time_s"]))
            defaults.append(fastest)
            if others:
                last_session = others[-1]["session"]
                defaults.append(
                    min(
                        (x for x in others if x["session"] == last_session),
                        key=lambda x: x["time_s"],
                    )
                )
            default_keys = list(
                dict.fromkeys(f"{x['file']}|{x['lap']}" for x in defaults)
            )
            sessions_n = len({x["session"] for x in all_laps})
            st.subheader(
                f"{track['name']}: {len(all_laps)} laps over {sessions_n} sessions"
            )
            picked_keys = st.multiselect(
                "Laps to compare (any session)",
                list(by_key),
                default=default_keys,
                format_func=lap_label,
                help="All laps are timed from the track's saved start/finish line, so "
                "the same distance into the lap is the same spot on the track.",
            )
            if not picked_keys:
                st.info("Pick some laps above.")
            else:
                picked_laps = [by_key[k] for k in picked_keys]
                longest = max(
                    lap_points(x["df"], x["row"])["lap_dist"].max() for x in picked_laps
                )
                grid_m = np.arange(0.0, longest, 2.0)
                grids = [lap_on_grid(x["df"], x["row"], grid_m) for x in picked_laps]
                ref_x, ref_g = picked_laps[0], grids[0]
                xs = u.short_from_m(grid_m)
                ref_pts = lap_points(df, ref_lap) if ref_lap is not None else None
                corner_x = apex_positions(ref_pts) if ref_pts is not None else []

                def day_chart(title: str, y_title: str) -> go.Figure:
                    fig = go.Figure()
                    vlines(fig, corner_x)
                    fig.update_layout(
                        title=title,
                        height=300,
                        margin=CHART_MARGIN,
                        xaxis_title=f"Distance into lap ({u.short})",
                        yaxis_title=y_title,
                        legend={"orientation": "h", "y": 1.15},
                    )
                    return fig

                speed_fig = day_chart("Speed", f"Speed ({u.speed})")
                gap_fig = day_chart(
                    f"Time gap vs {ref_x['session']} lap {ref_x['lap']}",
                    "Seconds (+ behind)",
                )
                for i, (x, g) in enumerate(zip(picked_laps, grids, strict=True)):
                    colour = LAP_COLOURS[i % len(LAP_COLOURS)]
                    nm = f"{x['session']} L{x['lap']}"
                    speed_fig.add_scatter(
                        x=xs,
                        y=u.speed_from_kmh(g["speed_kmh"]),
                        name=nm,
                        line={"color": colour},
                        hovertemplate=f"{nm}: %{{y:.1f}} {u.speed}<extra></extra>",
                    )
                    gap_fig.add_scatter(
                        x=xs,
                        y=g["lap_t"] - ref_g["lap_t"],
                        name=nm,
                        line={"color": colour},
                        hovertemplate=f"{nm}: %{{y:+.2f}}s<extra></extra>",
                    )
                st.plotly_chart(crosshair(speed_fig), width="stretch")
                st.plotly_chart(crosshair(gap_fig), width="stretch")

                best_t = min(x["time_s"] for x in picked_laps)
                rows = []
                for x in picked_laps:
                    pts = lap_points(x["df"], x["row"])
                    hr = (
                        pts["heart_rate"].mean()
                        if "heart_rate" in pts and pts["heart_rate"].notna().any()
                        else None
                    )
                    rows.append(
                        {
                            "Session": x["session"],
                            "Lap": x["lap"],
                            "Time": format_time(x["time_s"]),
                            "Gap": "fastest"
                            if x["time_s"] == best_t
                            else f"+{x['time_s'] - best_t:.2f}s",
                            f"Avg {u.speed}": round(
                                float(u.speed_from_kmh(x["row"]["avg_kmh"])), 1
                            ),
                            f"Max {u.speed}": round(
                                float(u.speed_from_kmh(x["row"]["max_kmh"])), 1
                            ),
                            "Avg HR": None if hr is None else round(float(hr)),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

                if len(picked_laps) >= 2:
                    other_x = picked_laps[1]
                    gap = (grids[1]["lap_t"] - ref_g["lap_t"]).to_numpy()
                    found = biggest_difference(gap, grid_m)
                    if found:
                        a, b, amount = found
                        mid = float(grid_m[(a + b) // 2])
                        where = (
                            where_on_lap(mid, ref_pts) if ref_pts is not None else ""
                        )
                        st.markdown(
                            f"**Biggest difference:** {other_x['session']} lap "
                            f"{other_x['lap']} {'lost' if amount > 0 else 'gained'} "
                            f"{abs(amount):.2f}s against {ref_x['session']} lap "
                            f"{ref_x['lap']} between {u.short_from_m(grid_m[a]):.0f} "
                            f"and {u.short_from_m(grid_m[b]):.0f} {u.short} into the "
                            f"lap{f' ({where})' if where else ''}."
                        )
                st.caption(
                    "Hover a chart for every lap's value at that point. Orange dotted "
                    "lines are this ride's corners."
                )


# ---------------------------------------------------------------- corners
if view == V_CORNERS:
    st.subheader("Corner analysis")
    if ref_lap is None:
        st.info("Corner analysis needs at least one clean lap.")
    elif too_many_corners:
        st.info(
            f"This lap has more than {MAX_CORNERS} bends, so it doesn't look like a lap of "
            "a track. Corner analysis is skipped."
        )
    elif not corners:
        st.info("No clear corners found on the best lap.")
    elif ctimes.empty:
        st.info("Corners found, but no laps could be timed through them.")
    else:
        summary = corner_summary(ctimes)
        turn_labels = {c.number: c.label for c in corners}
        worst = summary.loc[summary["avg_loss_s"].idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("Corners", len(corners), help=f"Found on lap {int(ref_lap['lap'])}")
        k2.metric(
            "Time on the table",
            f"{summary['avg_loss_s'].sum():.1f}s / lap",
            help="Your average time through each corner minus your best time through it, "
            "added up. Matching your own best in every corner would save this much.",
        )
        k3.metric(
            "Most to gain",
            f"Corner {int(worst['corner'])}",
            f"{worst['avg_loss_s']:.2f}s / lap",
            delta_color="off",
        )
        st.caption(
            "Corners are numbered from the start/finish line (orange markers on the map). "
            "Times run from just before each bend to just after it. Garmin records once a "
            "second, so treat apex speeds as approximate."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Corner": summary["corner"],
                    "Turn": summary["corner"].map(turn_labels),
                    "Best": summary["best_s"].map(lambda s: f"{s:.2f}s"),
                    "Best on lap": summary["best_lap"].astype(int),
                    "Average": summary["avg_s"].map(lambda s: f"{s:.2f}s"),
                    "Avg vs best": summary["avg_loss_s"].map(lambda s: f"+{s:.2f}s"),
                    "Consistency (±)": summary["spread_s"].map(lambda s: f"{s:.2f}s"),
                    f"Best min {u.speed}": u.speed_from_kmh(
                        summary["best_min_kmh"]
                    ).round(1),
                    f"Avg min {u.speed}": u.speed_from_kmh(
                        summary["avg_min_kmh"]
                    ).round(1),
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("Green = your best run through that corner, red = your worst.")
        st.plotly_chart(corner_heatmap(ctimes), width="stretch")
        st.caption(
            "Hover a square for that lap's entry, slowest-point and exit speeds."
        )
        if len(chosen) >= 2:
            ref_no = chosen[0]
            fig = go.Figure()
            for i, lap_no in enumerate(chosen[1:], start=1):
                diff = lap_vs_lap(ctimes, lap_no, ref_no)
                runs = ctimes[ctimes["lap"] == lap_no].set_index("corner")
                spd = [
                    [
                        f"{u.speed_from_kmh(runs.loc[n, k]):.1f}"
                        for k in ("entry_kmh", "min_kmh", "exit_kmh")
                    ]
                    for n in diff["corner"]
                ]
                fig.add_bar(
                    x=[f"C{n}" for n in diff["corner"]],
                    y=diff["delta_s"],
                    name=f"Lap {lap_no}",
                    marker_color=LAP_COLOURS[i % len(LAP_COLOURS)],
                    customdata=spd,
                    hovertemplate=f"Lap {lap_no}, %{{x}}: %{{y:+.2f}}s<br>In %{{customdata[0]}} "
                    f"· slowest %{{customdata[1]}} · out %{{customdata[2]}} {u.speed}"
                    "<extra></extra>",
                )
            fig.update_layout(
                title=f"Corner by corner vs lap {ref_no} (+ = slower, − = faster)",
                yaxis_title="Seconds",
                height=300,
                margin={"l": 0, "r": 0, "t": 40, "b": 0},
                barmode="group",
            )
            st.plotly_chart(fig, width="stretch")
        st.download_button(
            "Download corner times as CSV",
            ctimes.to_csv(index=False),
            file_name="corner_times.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------- line choice
if view == V_LINES:
    if ctimes.empty or not corners:
        st.info("Line choice needs corners: at least one clean lap on a track.")
    else:
        pick = st.selectbox(
            "Corner",
            [c.number for c in corners],
            format_func=lambda n: (
                f"Corner {n} ({next(c.label for c in corners if c.number == n)})"
            ),
        )
        corner = next(c for c in corners if c.number == pick)
        runs = ctimes[ctimes["corner"] == pick].sort_values("time_s")
        fastest_run, slowest_run = runs.iloc[0], runs.iloc[-1]
        cmap_ = folium.Map(
            location=[corner.lat, corner.lon], zoom_start=19, tiles="OpenStreetMap"
        )
        bounds = []

        def run_points(run: pd.Series) -> list[list[float]]:
            pts = df[(df["t"] >= run["entry_t"] - 1) & (df["t"] <= run["exit_t"] + 1)]
            return pts[["lat", "lon"]].to_numpy().tolist()

        for _, run in runs.iloc[1:-1].iterrows():
            folium.PolyLine(
                run_points(run),
                color="#999",
                weight=2,
                opacity=0.7,
                tooltip=f"Lap {int(run['lap'])}: {run['time_s']:.2f}s",
            ).add_to(cmap_)
        for run, colour, label in (
            (slowest_run, "#d7191c", "Slowest"),
            (fastest_run, "#1a9641", "Fastest"),
        ):
            pts = run_points(run)
            bounds += pts
            folium.PolyLine(
                pts,
                color=colour,
                weight=5,
                tooltip=f"{label}: lap {int(run['lap'])}, {run['time_s']:.2f}s",
            ).add_to(cmap_)
        for idx, colour, label in (
            (corner.entry_idx, "#555", "Corner entry line"),
            (corner.exit_idx, "#000", "Corner exit line"),
        ):
            folium.PolyLine(
                gate_latlon(df, gate_at(df, idx, gate_width)),
                color=colour,
                weight=4,
                tooltip=label,
            ).add_to(cmap_)
        if bounds:
            lats = [p[0] for p in bounds]
            lons = [p[1] for p in bounds]
            cmap_.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]])
        a, b = st.columns([3, 2])
        with a:
            st_folium(
                cmap_,
                height=420,
                use_container_width=True,
                returned_objects=[],
                key="corner_map",
            )
            st.caption(
                "Green = your fastest run through this corner, red = your slowest, grey = "
                "the rest. GPS is good to a few metres, so look for clear differences "
                "(inside vs outside, early vs late turn-in), not small wiggles."
            )
        with b:
            st.dataframe(
                pd.DataFrame(
                    {
                        "": ["Fastest", "Slowest"],
                        "Lap": [int(fastest_run["lap"]), int(slowest_run["lap"])],
                        "Time": [
                            f"{fastest_run['time_s']:.2f}s",
                            f"{slowest_run['time_s']:.2f}s",
                        ],
                        f"In {u.speed}": [
                            round(float(u.speed_from_kmh(r["entry_kmh"])), 1)
                            for r in (fastest_run, slowest_run)
                        ],
                        f"Slowest {u.speed}": [
                            round(float(u.speed_from_kmh(r["min_kmh"])), 1)
                            for r in (fastest_run, slowest_run)
                        ],
                        f"Out {u.speed}": [
                            round(float(u.speed_from_kmh(r["exit_kmh"])), 1)
                            for r in (fastest_run, slowest_run)
                        ],
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.metric(
                "Difference",
                f"{slowest_run['time_s'] - fastest_run['time_s']:.2f}s",
                help="Slowest minus fastest run through this corner.",
            )

# ---------------------------------------------------------------- heart rate & calories
if view == V_BODY:
    if not has_hr(df) and not total_kcal:
        st.info(
            "This file has no heart rate or calorie data (GPX exports often don't)."
        )
    else:
        h1, h2, h3, h4 = st.columns(4)
        hours = total / 3600
        h1.metric(
            "Calories",
            f"{total_kcal:.0f} kcal" if total_kcal else "—",
            help="Garmin's own total for the whole activity.",
        )
        h2.metric(
            "Per hour",
            f"{total_kcal / hours:.0f} kcal" if total_kcal and hours else "—",
        )
        if has_hr(df):
            h3.metric("Average HR", f"{df['heart_rate'].mean():.0f} bpm")
            h4.metric("Max HR", f"{df['heart_rate'].max():.0f} bpm")
            hr_fig = go.Figure()
            hr_fig.add_scatter(
                x=df["t"] / 60,
                y=df["heart_rate"],
                name="Heart rate",
                line={"color": "#d7191c"},
            )
            hr_fig.update_layout(
                xaxis_title="Minutes into activity",
                yaxis_title="bpm",
                height=280,
                margin=CHART_MARGIN,
                title="Heart rate (shaded = clean laps)",
                shapes=[
                    {
                        "type": "rect",
                        "x0": r.start_s / 60,
                        "x1": r.end_s / 60,
                        "yref": "paper",
                        "y0": 0,
                        "y1": 1,
                        "fillcolor": "rgba(31,119,180,0.08)",
                        "line": {"width": 0},
                    }
                    for r in clean.itertuples()
                ],
            )
            st.plotly_chart(crosshair(hr_fig), width="stretch")
            a, b = st.columns(2)
            bands = hr_band_minutes(df)
            band_fig = px.bar(
                bands, x="band", y="minutes", labels={"band": "", "minutes": "Minutes"}
            )
            band_fig.update_layout(
                height=260, margin=CHART_MARGIN, title="Time in heart-rate band"
            )
            a.plotly_chart(band_fig, width="stretch")
            if len(clean) >= 3 and "avg_hr" in body:
                both = clean[["lap", "time_s"]].join(body[["avg_hr"]])
                sc = px.scatter(
                    both,
                    x="avg_hr",
                    y="time_s",
                    text="lap",
                    labels={
                        "avg_hr": "Average HR on the lap (bpm)",
                        "time_s": "Lap time (s)",
                    },
                )
                sc.update_traces(textposition="top center")
                sc.update_layout(
                    height=260, margin=CHART_MARGIN, title="Lap time vs heart rate"
                )
                b.plotly_chart(sc, width="stretch")
                r = float(both["avg_hr"].corr(both["time_s"]))
                if r <= -0.4:
                    b.caption(
                        "Your faster laps came with a higher heart rate: pace is costing "
                        "effort, so fitness is part of the lap time."
                    )
                elif r >= 0.4:
                    b.caption(
                        "Your slower laps came with a higher heart rate, which can mean "
                        "you're working hard but not smoothly: tension, fighting the bike, "
                        "or tiring."
                    )
                else:
                    b.caption(
                        "No clear link between heart rate and lap time in this session."
                    )
        if total_kcal and "kcal" in body:
            st.caption(
                f"Per-lap calories (in the lap table) split Garmin's {total_kcal:.0f} kcal "
                "across the activity by heart rate, so they're estimates; together they add "
                "up to Garmin's figure. The rest was burned between laps."
            )

# ---------------------------------------------------------------- food & fuel
if view == V_FOOD:
    ride_start = df["time"].iloc[0]
    ride_end = df["time"].iloc[-1]
    # Which calendar day: local to where you rode (Garmin's offset), else this PC's.
    guess_day = (ride_start + local_offset({})).strftime("%Y-%m-%d")
    garmin_day = load_garmin_day(guess_day)
    offset = local_offset(garmin_day)
    day = (ride_start + offset).strftime("%Y-%m-%d")
    if day != guess_day:
        garmin_day = load_garmin_day(day)
    diary = load_diary(day)
    st.subheader(f"Food & fuel · {pd.Timestamp(day):%A %d %B %Y}")
    st.caption(
        f"From MyFitnessPal and Garmin, as synced by the garmin-connect project "
        f"({food_dir()}). Times are when food was **logged**, not necessarily when it "
        "was eaten."
    )
    if diary.empty:
        st.info(
            "Nothing logged in MyFitnessPal for this day, or it hasn't been synced yet "
            "(run the garmin-connect sync)."
        )
    else:
        eaten = diary["kcal"].sum()
        burned = garmin_day.get("total_kcal")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Logged", f"{eaten:.0f} kcal")
        f2.metric(
            "Burned (Garmin)",
            f"{burned:.0f} kcal" if burned else "—",
            help="Garmin's whole-day estimate: resting burn plus all activity.",
        )
        f3.metric(
            "Balance",
            f"{eaten - burned:+.0f} kcal" if burned else "—",
            delta_color="off",
        )
        f4.metric("This ride", f"{total_kcal:.0f} kcal" if total_kcal else "—")

        macros = diary[["carbs_g", "protein_g", "fat_g"]].sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Carbs", f"{macros['carbs_g']:.0f} g")
        m2.metric("Protein", f"{macros['protein_g']:.0f} g")
        m3.metric("Fat", f"{macros['fat_g']:.0f} g")

        # Timeline: when each item was logged, against when you rode.
        tl = logged_timeline(diary, offset)
        tfig = px.scatter(
            tl,
            x="logged_local",
            y="meal",
            size="kcal",
            color="meal",
            hover_name="item",
            hover_data={
                "kcal": ":.0f",
                "carbs_g": ":.0f",
                "protein_g": ":.0f",
                "logged_local": "|%H:%M",
                "meal": False,
            },
            size_max=30,
            labels={"logged_local": "Time logged", "meal": ""},
        )
        local_start = (ride_start + offset).tz_localize(None)
        local_end = (ride_end + offset).tz_localize(None)
        tfig.update_layout(
            height=300,
            margin=CHART_MARGIN,
            title="When food was logged (bubble size = calories)",
            showlegend=False,
            shapes=[
                {
                    "type": "rect",
                    "x0": local_start,
                    "x1": local_end,
                    "yref": "paper",
                    "y0": 0,
                    "y1": 1,
                    "fillcolor": "rgba(215,25,28,0.12)",
                    "line": {"width": 0},
                }
            ],
            annotations=[
                {
                    "x": local_start,
                    "y": 1,
                    "yref": "paper",
                    "text": "this ride",
                    "showarrow": False,
                    "xanchor": "left",
                    "yanchor": "bottom",
                    "font": {"color": "#d7191c"},
                }
            ],
        )
        tfig.update_xaxes(tickformat="%-I:%M %p")
        st.plotly_chart(tfig, width="stretch")

        st.markdown("**What the day's food says about the ride**")
        ordered = clean.sort_values("lap")
        third = max(2, len(ordered) // 3)
        fade = (
            float(
                ordered["time_s"].tail(third).mean()
                - ordered["time_s"].head(third).mean()
            )
            if len(ordered) >= 6
            else None
        )
        for note in fuel_notes(diary, garmin_day, ride_start, total_kcal, fade):
            st.markdown(f"- {note}")
        st.caption(
            "General sports-nutrition context from what was logged, not medical or "
            "dietary advice."
        )

        a, b = st.columns([3, 2])
        with a:
            st.markdown("**Everything logged**")
            tl = tl.sort_values("logged_local")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Logged": tl["logged_local"]
                        .dt.strftime("%I:%M %p")
                        .str.lstrip("0"),
                        "Meal": tl["meal"],
                        "Food": tl["item"],
                        "kcal": tl["kcal"].round(0).astype(int),
                        "Carbs g": tl["carbs_g"].round(0).astype(int),
                        "Protein g": tl["protein_g"].round(0).astype(int),
                        "Fat g": tl["fat_g"].round(0).astype(int),
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        with b:
            st.markdown("**By meal**")
            mt = meal_totals(diary)
            st.dataframe(
                pd.DataFrame(
                    {
                        "Meal": mt["meal"],
                        "kcal": mt["kcal"].round(0).astype(int),
                        "Carbs g": mt["carbs_g"].round(0).astype(int),
                        "Protein g": mt["protein_g"].round(0).astype(int),
                        "Fat g": mt["fat_g"].round(0).astype(int),
                    }
                ),
                hide_index=True,
                width="stretch",
            )

# ---------------------------------------------------------------- starts
if view == V_STARTS:
    targets = [20, 30] if u == US else [30, 50]
    starts = find_starts(df, [t / u.speed_from_kmh(1.0) for t in targets])
    st.caption(
        "Every launch from a standstill (stopped for 3 s or more), timed from when you "
        "start rolling. Times are interpolated between once-a-second points, so they're "
        "good to a few tenths. A gate-drop reaction time needs a far faster sensor than "
        "a watch, so it isn't shown."
    )
    if holeshot_gate is None:
        st.info(
            "**Holeshot:** to time your run to the first turn, choose **Holeshot line** "
            "under 'Clicking the map places the…' in the sidebar and click the map at "
            "the first turn after the start. Save the track and it's remembered for "
            "every race there."
        )
    if starts.empty:
        st.info("No starts from a standstill found in this activity.")
    else:
        if holeshot_gate is not None:
            starts = holeshot_times(df, starts, holeshot_gate)
        table = {
            "Start": starts["start"],
            "At": starts["launch_s"].map(format_time),
            "Stopped for": starts["stopped_s"].map(lambda s: f"{s:.0f}s"),
        }
        for k, target in enumerate(targets):
            table[f"0–{target} {u.speed}"] = starts[f"to_{k}_s"].map(
                lambda s: "—" if pd.isna(s) else f"{s:.1f}s"
            )
        last = len(targets) - 1
        table[f"Distance to {targets[last]} {u.speed} ({u.short})"] = starts[
            f"to_{last}_m"
        ].map(lambda m: "—" if pd.isna(m) else f"{u.short_from_m(m):.0f}")
        table[f"Top {u.speed} in first 10s"] = u.speed_from_kmh(
            starts["top_10s_kmh"]
        ).round(1)
        if "holeshot_s" in starts:
            table["To holeshot line"] = starts["holeshot_s"].map(
                lambda s: "—" if pd.isna(s) else f"{s:.2f}s"
            )
            table[f"{u.speed} at holeshot"] = starts["holeshot_kmh"].map(
                lambda v: "—" if pd.isna(v) else f"{u.speed_from_kmh(v):.1f}"
            )
            table[f"Holeshot distance ({u.short})"] = starts["holeshot_m"].map(
                lambda m: "—" if pd.isna(m) else f"{u.short_from_m(m):.0f}"
            )
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        if "holeshot_s" in starts and starts["holeshot_s"].notna().any():
            b = starts.loc[starts["holeshot_s"].idxmin()]
            h1, h2, h3 = st.columns(3)
            h1.metric(
                "Best holeshot",
                f"{b['holeshot_s']:.2f}s",
                help=f"Start {int(b['start'])}",
            )
            h2.metric(
                "Speed at the line",
                f"{u.speed_from_kmh(b['holeshot_kmh']):.1f} {u.speed}",
            )
            h3.metric("Starts timed", int(starts["holeshot_s"].notna().sum()))
        best_col = f"to_{last}_s"
        if starts[best_col].notna().sum() >= 2:
            b = starts.loc[starts[best_col].idxmin()]
            st.markdown(
                f"Best launch: start {int(b['start'])}, 0–{targets[last]} {u.speed} in "
                f"{b[best_col]:.1f}s."
            )

# ---------------------------------------------------------------- elevation
if view == V_ELEV:
    st.caption(
        "From the watch's barometric altitude. It shows the track's hills, but not "
        "jumps: a jump face is crossed in under a second and the barometer smooths over "
        "several, so airtime can't be measured from a watch. With a GoPro on the bike "
        "it can: see 🪂 Jumps & airtime."
    )
    if not has_altitude(df):
        st.info("This file has no altitude data.")
    elif ref_lap is None:
        st.info("The elevation profile needs at least one clean lap.")
    else:
        elev_laps = chosen or [int(ref_lap["lap"])]
        align = st.toggle(
            "Line laps up (remove barometer drift)",
            value=True,
            help="The watch works out altitude from air pressure, which drifts with the "
            "weather and the watch warming up, often by several metres in half an hour. "
            "It corrects each lap to match the first one, including drift that builds "
            "up during the lap, so the shapes line up.",
        )
        ref_prof = elevation_profile(df, laps[laps["lap"] == elev_laps[0]].iloc[0])
        ef = go.Figure()
        shifts = []
        for i, lap_no in enumerate(elev_laps):
            prof = elevation_profile(df, laps[laps["lap"] == lap_no].iloc[0])
            fix = drift_correction(prof, ref_prof) if align else np.zeros(len(prof))
            shifts.append((lap_no, float(np.mean(fix)) if len(fix) else 0.0))
            ef.add_scatter(
                x=u.short_from_m(prof["lap_dist"]),
                y=u.short_from_m(prof["alt_m"] - fix),
                name=f"Lap {lap_no}",
                line={"color": LAP_COLOURS[i % len(LAP_COLOURS)], "width": 1.5},
                hovertemplate=f"Lap {lap_no}: %{{y:.1f}} {u.short}<extra></extra>",
            )
        if align and len(clean) >= 3:
            ref_row = laps[laps["lap"] == elev_laps[0]].iloc[0]
            tp = track_profile(df, clean, ref_row)
            ef.add_scatter(
                x=u.short_from_m(tp["lap_dist"]),
                y=u.short_from_m(tp["alt_m"]),
                name=f"Track profile ({len(clean)} laps)",
                line={"color": "#888", "width": 4},
                opacity=0.8,
                customdata=tp["laps"],
                hovertemplate=f"Track profile: %{{y:.1f}} {u.short} "
                "(middle of %{customdata} laps)<extra></extra>",
            )
        crests = find_crests(df, ref_lap)
        if crests:
            vlines(
                ef, [float(u.short_from_m(c.lap_dist_m)) for c in crests], prefix="▲"
            )
        ef.update_layout(
            xaxis_title=f"Distance into lap ({u.short})",
            yaxis_title=f"Altitude ({u.short})",
            height=320,
            margin=CHART_MARGIN,
            title="Elevation profile",
        )
        st.plotly_chart(crosshair(ef), width="stretch")
        first_c, last_c = clean.iloc[0], clean.iloc[-1]
        drift = align_offset(
            elevation_profile(df, last_c), elevation_profile(df, first_c)
        )
        moved = [
            f"lap {n} {u.short_from_m(-s):+.0f} {u.short}" for n, s in shifts[1:] if s
        ]
        st.caption(
            "Why laps don't line up on their own: the watch measures air pressure, not "
            f"height. Between lap {int(first_c['lap'])} and lap {int(last_c['lap'])} its "
            f"reading of the same track drifted by {abs(u.short_from_m(drift)):.0f} "
            f"{u.short} ({'down' if drift < 0 else 'up'}), as the weather and the watch's "
            "temperature changed. The shape of the hills is still right, which is what "
            "the lined-up view shows. The thick grey line is the middle of all your "
            "clean laps at each point: the steadiest picture of the track."
            + (f" Shifted: {', '.join(moved)}." if align and moved else "")
        )
        if crests:
            per = crest_laps(df, clean, crests)
            rows = []
            for c in crests:
                seen = per[per["crest"] == c.number]
                rows.append(
                    {
                        "Crest": f"▲{c.number}",
                        f"Into lap ({u.short})": round(
                            float(u.short_from_m(c.lap_dist_m))
                        ),
                        f"Height ({u.short})": round(
                            float(u.short_from_m(c.height_m)), 1
                        ),
                        "Seen on laps": f"{int(seen['seen'].sum())} of {len(seen)}",
                        f"Avg {u.speed} over top": round(
                            float(u.speed_from_kmh(seen["speed_kmh"].mean())), 1
                        )
                        if len(seen)
                        else None,
                        f"Best {u.speed} over top": round(
                            float(u.speed_from_kmh(seen["speed_kmh"].max())), 1
                        )
                        if len(seen)
                        else None,
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(
                "'Seen on laps' is how often the hilltop showed up in the altitude on each "
                "lap; the barometer drifts, so low counts are less certain."
            )
        else:
            st.caption("No clear hilltops on this lap.")

# ---------------------------------------------------------------- track history
if view == V_HISTORY:
    track = st.session_state.get("track")
    if not track:
        st.info(
            "Save this track (sidebar → Track) to see every session you've ridden "
            "here, your progress, and your all-time best laps."
        )
    else:
        files = list_activities(ACTIVITIES_DIR)
        hist, leaders = track_history(
            files,
            track,
            load=lambda p: prepare_file(str(p), p.stat().st_mtime),
            date_of=activity_date,
        )
        st.subheader(f"{track['name']}")
        if hist.empty:
            st.info("No sessions with clean laps at this track yet.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Sessions", len(hist))
            m2.metric("All-time best", format_time(hist["best_s"].min()))
            m3.metric("Clean laps", int(hist["clean"].sum()))
            label = (
                hist["date"] + " #" + (hist.groupby("date").cumcount() + 1).astype(str)
            )
            pf = go.Figure()
            pf.add_scatter(
                x=label, y=hist["best_s"], name="Best lap", mode="lines+markers"
            )
            pf.add_scatter(
                x=label, y=hist["avg_s"], name="Average lap", mode="lines+markers"
            )
            pf.update_layout(
                yaxis_title="Seconds",
                height=300,
                margin=CHART_MARGIN,
                title="Progress: best and average lap per session",
            )
            st.plotly_chart(crosshair(pf), width="stretch")
            a, b = st.columns(2)
            with a:
                st.markdown("**Sessions**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Date": hist["date"],
                            "Clean laps": hist["clean"],
                            "Best": hist["best_s"].map(format_time),
                            "Average": hist["avg_s"].map(format_time),
                            "Consistency (±)": hist["spread_s"].map(
                                lambda s: f"{s:.1f}s"
                            ),
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            with b:
                st.markdown("**Your top 10 laps here**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "#": leaders["rank"],
                            "Time": leaders["time_s"].map(format_time),
                            "Date": leaders["date"],
                            "Lap": leaders["lap"],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            st.caption(
                "Every activity in the activities folder that rides through this track's "
                "saved start/finish line counts, using the line width saved with the track."
            )
