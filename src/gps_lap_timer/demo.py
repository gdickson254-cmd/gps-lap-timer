"""A synthetic demo track: several laps of a small loop, written as GPX bytes.

Lets the program be tried without a Garmin file. The data is generated, not recorded.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np


def demo_gpx(laps: int = 5, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    lat0, lon0 = 51.5, -0.12
    # A rounded, slightly wobbly loop ~600 m around.
    a, b = 120.0, 70.0
    start = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
    t = 0.0
    points = []
    for _ in range(laps):
        pace = 1.35 + rng.normal(0, 0.08)  # walking speed in m/s, varies per lap
        theta = 0.0
        while theta < 2 * math.pi:
            r_wobble = 1 + 0.15 * math.sin(3 * theta)
            x = a * math.cos(theta) * r_wobble + rng.normal(0, 1.5)
            y = b * math.sin(theta) * r_wobble + rng.normal(0, 1.5)
            lat = lat0 + math.degrees(y / 6_371_000)
            lon = lon0 + math.degrees(x / (6_371_000 * math.cos(math.radians(lat0))))
            points.append((start + timedelta(seconds=t), lat, lon))
            # Arc length per step at 1 Hz, slower on the tight ends.
            speed = pace * (0.8 + 0.2 * abs(math.sin(theta)))
            ds_dtheta = math.hypot(a * math.sin(theta), b * math.cos(theta)) * r_wobble
            theta += speed / ds_dtheta
            t += 1.0
    trkpts = "\n".join(
        f'<trkpt lat="{lat:.7f}" lon="{lon:.7f}"><time>{ts:%Y-%m-%dT%H:%M:%SZ}</time></trkpt>'
        for ts, lat, lon in points
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="gps-lap-timer demo" xmlns="http://www.topografix.com/GPX/1/1">'
        f"<trk><name>Demo loop</name><trkseg>\n{trkpts}\n</trkseg></trk></gpx>"
    ).encode()
