# GPS Lap Timer

Motocross-style lap analysis for rides recorded on a Garmin watch: lap times, corners,
coaching notes, speed and braking maps, holeshots, heart rate and progress over time.
It runs in your browser.

## What it does

- **Lap timing:** the start/finish line is placed automatically (or click the map); pit
  stops and cut-throughs are flagged and left out of best and average laps.
- **Where you can improve:** plain-English notes worked out from your laps (your ideal lap,
  the corners and straights costing the most time, and why).
- **Map views:** laps, speed, braking and acceleration, and your fastest possible line.
- **Lap comparison:** speed, time gap and heart rate along the lap, with a hover line and
  click-to-pin details.
- **Compare days:** overlay laps from any session at a saved track.
- **Corners:** found automatically; time, entry, slowest and exit speed for every lap.
- **Line choice:** your fastest and slowest line through a corner, zoomed in.
- **Starts and holeshot:** launch times and time to the first turn.
- **Heart rate and calories, elevation (with barometer-drift correction), track history**
  and a personal leaderboard.

Garmin watches record once a second, so times are good to a few tenths and speeds through
corners are approximate. The app says so where it matters.

## The public demo

`streamlit_app.py` runs the app in demo mode with the sample rides in `demo_rides/`
(7 sessions at the Bluff Creek riding area, Iowa). Visitors can also drop in their own
Garmin `.fit`, `.zip` or `.gpx` file; it's analysed in their browser session and not kept.
Personal features (Garmin download, database, food diary) are off in the demo.

Session 4 also has GoPro HERO13 footage of all 12 laps: the **Video** view plays it with a
live overlay (lap, lap time, speed, corner, mini-map) and jump-to-lap/corner buttons, and
**Jumps & airtime** measures every jump from the camera's accelerometer. The clip streams
from this repo's `demo-video-1` release; its GPS and accelerometer data are in
`demo_videos/` (re-encoding a video drops GoPro's own telemetry track).

## Run it yourself

Needs Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```powershell
uv run gps-lap-timer          # full app, your rides in activities/
uv run streamlit run streamlit_app.py   # the demo
```

Optional extras in the full app:

- `uv run gps-lap-timer-fetch --days 30`: download your rides from Garmin Connect.
- `uv run gps-lap-timer-db-setup`: save every analysed ride to a local PostgreSQL database.

## Develop

```powershell
uv run pytest
uv run ruff check .
```
