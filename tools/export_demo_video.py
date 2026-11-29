"""Write the telemetry file and manifest for a published demo clip.

The clip itself is cut and re-encoded with ffmpeg (which drops GoPro's
telemetry track), so this saves the same stretch of GPS, accelerometer and
engine-speed (heard in the sound, for the gear) data,
re-timed to the clip, next to a small manifest the public demo reads.

    uv run python tools/export_demo_video.py SOURCE.MP4 START_S END_S NAME URL "TITLE"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from gps_lap_timer.gears import engine_for_video
from gps_lap_timer.gopro import read_video, save_telemetry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo_videos"


def main() -> None:
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    source, start, end, name, url, title = sys.argv[1:]
    video = read_video(Path(source))
    # Engine speed from the original's sound, so the demo can show the gear.
    engine = engine_for_video(Path(source))
    if engine is not None:
        video.engine = engine
    OUT.mkdir(exist_ok=True)
    tele = OUT / f"{name}.telemetry.json.gz"
    save_telemetry(video, tele, float(start), float(end))
    manifest = OUT / "videos.json"
    items = (
        json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    )
    items = [i for i in items if i["telemetry"] != tele.name]
    items.append({"title": title, "url": url, "telemetry": tele.name})
    manifest.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"wrote {tele.name} ({tele.stat().st_size / 1e6:.1f} MB) and {manifest.name}")


if __name__ == "__main__":
    main()
