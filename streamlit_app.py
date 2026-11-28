"""Entry point for the public demo (Streamlit Community Cloud runs this file).

Runs the normal app in demo mode: only the sample rides in demo_rides/ and the
track in demo_tracks.json; no Garmin download, database or food diary, and
nothing is saved. Your own copy (`uv run gps-lap-timer`) is unaffected.
"""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "src" / "gps_lap_timer"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Streamlit Cloud pulls new code into the running server, which re-runs this
# file but keeps already-imported modules in memory, so new code could meet an
# old copy of a module (an ImportError). When any source file changes, forget
# the app's modules so they're imported fresh. (Unchanged: nothing reloads.)
_signature = tuple(sorted((p.name, p.stat().st_mtime_ns) for p in PACKAGE.glob("*.py")))
if getattr(sys, "_gps_lap_timer_signature", None) != _signature:
    for _name in [m for m in sys.modules if m.split(".")[0] == "gps_lap_timer"]:
        del sys.modules[_name]
    sys._gps_lap_timer_signature = _signature
os.environ["GPS_LAP_TIMER_DEMO"] = "1"
os.environ["GPS_LAP_TIMER_ACTIVITIES"] = str(ROOT / "demo_rides")
os.environ["GPS_LAP_TIMER_TRACKS"] = str(ROOT / "demo_tracks.json")
os.environ["GPS_LAP_TIMER_FOOD_DIR"] = str(ROOT / "no-food-data")
os.environ["LAP_TIMER_DATABASE_URL"] = ""
# Published demo clips: title, stream URL and the clip's GPS/accelerometer file.
os.environ["GPS_LAP_TIMER_DEMO_VIDEOS"] = str(ROOT / "demo_videos" / "videos.json")
# The demo ride day's air temperatures, saved ahead (the demo never looks any up).
os.environ["GPS_LAP_TIMER_WEATHER_CACHE"] = str(ROOT / "demo_weather.json")

runpy.run_path(str(ROOT / "src" / "gps_lap_timer" / "app.py"), run_name="__main__")
