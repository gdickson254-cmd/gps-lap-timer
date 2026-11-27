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
sys.path.insert(0, str(ROOT / "src"))
os.environ["GPS_LAP_TIMER_DEMO"] = "1"
os.environ["GPS_LAP_TIMER_ACTIVITIES"] = str(ROOT / "demo_rides")
os.environ["GPS_LAP_TIMER_TRACKS"] = str(ROOT / "demo_tracks.json")
os.environ["GPS_LAP_TIMER_FOOD_DIR"] = str(ROOT / "no-food-data")
os.environ["LAP_TIMER_DATABASE_URL"] = ""
# Published demo clips: title, stream URL and the clip's GPS/accelerometer file.
os.environ["GPS_LAP_TIMER_DEMO_VIDEOS"] = str(ROOT / "demo_videos" / "videos.json")

runpy.run_path(str(ROOT / "src" / "gps_lap_timer" / "app.py"), run_name="__main__")
