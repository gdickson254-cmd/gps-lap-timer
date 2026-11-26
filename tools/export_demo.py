"""Build the shareable demo data from your own rides.

Exports the rides that go through a saved track to plain ride CSVs in
demo_rides/ (only time, position, altitude, speed, heart rate and the session's
calorie total: no Garmin profile, device or activity IDs), and writes
demo_tracks.json with just that track.

    uv run python tools/export_demo.py "Bluff Creek Middle Track"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from gps_lap_timer.laps import add_metrics
from gps_lap_timer.loader import activity_date, list_activities, load_track, to_ride_csv
from gps_lap_timer.tracks import index_for_line, load_tracks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo_rides"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    track = next((t for t in load_tracks() if t["name"] == name), None)
    if track is None:
        sys.exit(f"No saved track called {name!r}.")
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.csv"):
        old.unlink()  # this folder is generated: rebuild it from scratch
    # Oldest first, so the session numbers follow the order you rode them.
    rides = sorted(
        list_activities(ROOT / "activities"), key=lambda p: (activity_date(p), p.name)
    )
    count: dict[str, int] = {}
    for path in rides:
        raw = load_track(path.name, path.read_bytes())
        if index_for_line(add_metrics(raw), track["start"]) is None:
            continue  # not ridden at this track (e.g. a walk): never exported
        day = activity_date(path)
        count[day] = count.get(day, 0) + 1
        out = OUT / f"{day}_{name.lower().replace(' ', '-')}_{count[day]}.csv"
        out.write_text(to_ride_csv(raw), encoding="utf-8")
        print(f"{path.name} -> {out.name}")
    (ROOT / "demo_tracks.json").write_text(
        json.dumps({"tracks": [track]}, indent=2), encoding="utf-8"
    )
    print(f"Wrote {sum(count.values())} rides and demo_tracks.json")


if __name__ == "__main__":
    main()
