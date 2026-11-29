"""Build the synced video player: the GoPro video with a live overlay (lap, lap
time, speed, corner), a mini track map with a moving dot, and buttons that jump
to any lap or corner. It all runs in the browser, so playback never waits on
the app.
"""

from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from gps_lap_timer.corners import Corner
from gps_lap_timer.gopro import VideoInfo, ride_to_video, video_to_ride
from gps_lap_timer.laps import format_time
from gps_lap_timer.units import Units

STEP_S = 0.25  # overlay resolution along the video


def build_timeline(
    ride: pd.DataFrame,
    laps: pd.DataFrame,
    corner_runs: pd.DataFrame,
    corners: list[Corner],
    video: VideoInfo,
    lag: float,
    u: Units,
    temp_c=None,
    gears: pd.DataFrame | None = None,
) -> dict:
    """Everything the player needs, as plain lists (JSON-ready).

    `temp_c` is the air temperature (°C) at each of the ride's points, if known.
    `gears` is the gear heard in the video's sound (gears.gear_track), if known.
    """
    vt = np.arange(0.0, video.duration_s, STEP_S)
    rt = video_to_ride(vt, video, ride, lag)
    t = ride["t"].to_numpy()
    ok = ~np.isnan(rt)
    speed = np.full(len(vt), np.nan)
    speed[ok] = u.speed_from_kmh(np.interp(rt[ok], t, ride["speed_kmh"].to_numpy()))
    # Heart rate (from the watch) and how hard that is relative to this ride's
    # peak: the colour of the heart in the overlay.
    hr = np.full(len(vt), np.nan)
    hr_peak = None
    if "heart_rate" in ride and ride["heart_rate"].notna().mean() > 0.5:
        bpm = ride["heart_rate"].astype(float).interpolate(limit_direction="both")
        hr[ok] = np.interp(rt[ok], t, bpm.to_numpy())
        hr_peak = float(bpm.max())
    # Air temperature (weather history at the track), if known.
    temp = np.full(len(vt), np.nan)
    if temp_c is not None:
        temp[ok] = u.temp_from_c(np.interp(rt[ok], t, np.asarray(temp_c, dtype=float)))
    # Gear: on the video's own clock (it comes from the same file's sound).
    gear = None
    if gears is not None and not gears.empty:
        gt = gears["video_t"].to_numpy(float)
        near = np.clip(np.searchsorted(gt, vt), 1, len(gt) - 1)
        near = np.where(
            np.abs(gt[near - 1] - vt) <= np.abs(gt[near] - vt), near - 1, near
        )
        g = gears["gear"].to_numpy(int)[near]
        g[np.abs(gt[near] - vt) > 0.5] = 0  # no reading close enough
        gear = [int(v) if v else None for v in g]
    x = np.full(len(vt), np.nan)
    y = np.full(len(vt), np.nan)
    x[ok] = np.interp(rt[ok], t, ride["x"].to_numpy())
    y[ok] = np.interp(rt[ok], t, ride["y"].to_numpy())

    lap_no = np.zeros(len(vt), dtype=int)
    lap_el = np.full(len(vt), np.nan)
    for row in laps.itertuples():
        inside = ok & (rt >= row.start_s) & (rt < row.end_s)
        lap_no[inside] = int(row.lap)
        lap_el[inside] = rt[inside] - row.start_s

    labels = {c.number: c.label for c in corners}
    corner_at = [""] * len(vt)
    if not corner_runs.empty:
        for r in corner_runs.itertuples():
            inside = np.flatnonzero(ok & (rt >= r.entry_t) & (rt <= r.exit_t))
            for i in inside:
                corner_at[i] = f"Corner {r.corner} ({labels.get(r.corner, '')})"

    # Mini-map frame: the whole ride's path, scaled into a 0..1 box (north up).
    xs, ys = ride["x"].to_numpy(), ride["y"].to_numpy()
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    span = max(x1 - x0, y1 - y0, 1.0)

    def nx(v):
        return np.round((v - x0) / span, 4)

    def ny(v):
        return np.round(1 - (v - y0) / span, 4)

    keep = slice(None, None, max(1, len(xs) // 600))  # ~600 points is plenty
    path = [
        [float(a), float(b)] for a, b in zip(nx(xs[keep]), ny(ys[keep]), strict=True)
    ]

    chapters = []
    for row in laps.itertuples():
        v_start = float(ride_to_video(np.array([row.start_s]), video, ride, lag)[0])
        if np.isnan(v_start):
            continue
        status = "" if row.status == "clean" else " ⚠"
        entry = {
            "lap": int(row.lap),
            "label": f"Lap {row.lap} · {format_time(row.time_s)}{status}",
            "t": round(v_start, 2),
            "corners": [],
        }
        if not corner_runs.empty:
            for r in corner_runs[corner_runs["lap"] == row.lap].itertuples():
                v_c = float(ride_to_video(np.array([r.entry_t]), video, ride, lag)[0])
                if not np.isnan(v_c):
                    entry["corners"].append(
                        {
                            "label": f"C{r.corner}",
                            "title": f"Corner {r.corner} ({labels.get(r.corner, '')}): "
                            f"{r.time_s:.2f}s · in {u.speed_from_kmh(r.entry_kmh):.0f} · "
                            f"slowest {u.speed_from_kmh(r.min_kmh):.0f} · out "
                            f"{u.speed_from_kmh(r.exit_kmh):.0f} {u.speed}",
                            "t": round(max(v_c - 2.0, 0.0), 2),  # 2 s lead-in
                        }
                    )
        chapters.append(entry)

    def clean_list(a, digits=2):
        return [None if np.isnan(v) else round(float(v), digits) for v in a]

    return {
        "step": STEP_S,
        "speed": clean_list(speed, 1),
        "hr": clean_list(hr, 0),
        "hrPeak": hr_peak,
        "temp": clean_list(temp, 0) if temp_c is not None else None,
        "tempUnit": u.temp,
        "gear": gear,
        "lap": lap_no.tolist(),
        "lapEl": clean_list(lap_el, 2),
        "corner": corner_at,
        "x": [None if np.isnan(v) else float(v) for v in nx(x)],
        "y": [None if np.isnan(v) else float(v) for v in ny(y)],
        "path": path,
        "chapters": chapters,
        "unit": u.speed,
    }


def player_html(url: str, timeline: dict, start_t: float = 0.0) -> str:
    data = json.dumps(timeline)
    return f"""
<div id="wrap" style="font-family: system-ui, sans-serif; color: #eee;">
  <div style="position: relative; width: 100%; background: #000;">
    <video id="v" controls preload="metadata" playsinline
           style="width: 100%; display: block; max-height: 520px;">
      <source src="{html.escape(url)}" type="video/mp4">
    </video>
    <!-- One row across the top: on the left the lap/speed box with temperature
         and heart rate on one line under it; the map alone in the top-right
         corner. They share the width and shrink on narrow screens (sizes use
         the player's width), so they never overlap. -->
    <div style="position: absolute; top: 8px; left: 8px; right: 8px; display: flex;
         justify-content: space-between; align-items: flex-start; gap: 8px;
         pointer-events: none;">
      <div style="flex: 0 1 auto; max-width: 60%; display: flex;
           flex-direction: column; align-items: flex-start; gap: 4px;">
        <div id="hud" style="padding: 6px 10px; background: rgba(0,0,0,.6);
             border-radius: 8px; line-height: 1.35;
             font-size: clamp(11px, 2.6vw, 15px);">
          <div id="lap" style="font-weight: 700; white-space: nowrap;">—</div>
          <div id="speed" style="font-size: clamp(16px, 5vw, 26px); font-weight: 800;
               white-space: nowrap;">—</div>
          <div id="corner" style="color: #ffb347;"></div>
        </div>
        <div style="display: flex; gap: 4px; flex-wrap: nowrap;">
          <div id="temp" style="flex: 0 0 auto; padding: 2px 8px; border-radius: 6px;
               display: none; background: rgba(0,0,0,.6); font-weight: 700;
               white-space: nowrap; font-size: clamp(10px, 2.2vw, 13px);
               color: #eee;"></div>
          <div id="hr" style="flex: 0 0 auto; padding: 2px 8px; border-radius: 6px;
               background: rgba(0,0,0,.6); font-weight: 700; white-space: nowrap;
               font-size: clamp(10px, 2.2vw, 13px);"></div>
        </div>
      </div>
      <svg id="map" viewBox="-0.05 -0.05 1.1 1.1" style="flex: 0 0 auto;
           width: clamp(84px, 26vw, 150px); aspect-ratio: 1 / 1;
           background: rgba(0,0,0,.55); border-radius: 8px;">
        <polyline id="path" fill="none" stroke="#aaa" stroke-width="0.012"
                  stroke-linejoin="round" />
        <circle id="dot" r="0.035" fill="#e6007e" stroke="#fff" stroke-width="0.01" />
      </svg>
    </div>
    <!-- Gear (heard in the engine sound), bottom right, above the controls bar. -->
    <div style="position: absolute; right: 8px; bottom: 64px; min-width: 3.2em;
         padding: 3px 8px 4px; border-radius: 8px; background: rgba(0,0,0,.6);
         text-align: center; pointer-events: none; line-height: 1.15;
         font-size: clamp(10px, 2.2vw, 13px);">
      <div style="font-weight: 600; color: #bbb;">Gear:</div>
      <div id="gear" style="font-weight: 800; font-size: clamp(16px, 4.5vw, 24px);">—</div>
    </div>
  </div>
  <div id="chapters" style="margin-top: 8px; max-height: 210px; overflow-y: auto;
       font-size: 13px; color: #ddd;"></div>
</div>
<script>
const D = {data};
const v = document.getElementById('v');
// The last gear heard at or before each moment (so seeking back works too).
const lastGear = [];
(D.gear || []).reduce((last, g, k) => (lastGear[k] = g || last), null);
document.getElementById('path').setAttribute('points',
  D.path.map(p => p[0] + ',' + p[1]).join(' '));
function fmt(s) {{
  if (s === null || isNaN(s)) return '';
  const m = Math.floor(s / 60), r = (s - 60 * m).toFixed(1).padStart(4, '0');
  return m + ':' + r;
}}
function update() {{
  const i = Math.min(Math.round(v.currentTime / D.step), D.speed.length - 1);
  const lap = D.lap[i];
  document.getElementById('lap').textContent =
    lap ? ('Lap ' + lap + ' · ' + fmt(D.lapEl[i])) : 'Not on a lap';
  const s = D.speed[i];
  document.getElementById('speed').textContent =
    (s === null ? '—' : Math.round(s)) + ' ' + D.unit;
  const h = D.hr[i], hrEl = document.getElementById('hr');
  if (h === null || h === undefined) {{ hrEl.textContent = ''; hrEl.style.display = 'none'; }}
  else {{
    // Effort relative to this ride's peak heart rate: blue easy ... red near the peak.
    const f = D.hrPeak ? h / D.hrPeak : 0;
    hrEl.style.color = f >= 0.95 ? '#ff4d4d' : f >= 0.88 ? '#ff9f43'
      : f >= 0.80 ? '#ffd93d' : f >= 0.70 ? '#6bcB77' : '#74b9ff';
    hrEl.style.display = '';
    hrEl.textContent = '♥ ' + Math.round(h) + ' bpm';
  }}
  const tc = D.temp ? D.temp[i] : null, tEl = document.getElementById('temp');
  if (tc === null || tc === undefined) {{ tEl.style.display = 'none'; }}
  else {{ tEl.style.display = ''; tEl.textContent = '🌡 ' + Math.round(tc) + D.tempUnit; }}
  const g = D.gear ? D.gear[i] : null, gEl = document.getElementById('gear');
  // Always shown: the gear heard now, or (dimmed) the last one heard while it
  // can't be told (in the air, clutch in…); a dash only before the first.
  const lg = lastGear[i];
  gEl.textContent = g ? String(g) : (lg ? String(lg) : '—');
  gEl.style.opacity = g ? '1' : '0.55';
  document.getElementById('corner').textContent = D.corner[i] || '';
  const dot = document.getElementById('dot');
  if (D.x[i] === null) {{ dot.style.display = 'none'; }}
  else {{ dot.style.display = ''; dot.setAttribute('cx', D.x[i]); dot.setAttribute('cy', D.y[i]); }}
  if (!v.paused) requestAnimationFrame(update);
}}
v.addEventListener('play', () => requestAnimationFrame(update));
v.addEventListener('seeked', update);
v.addEventListener('loadedmetadata', () => {{ v.currentTime = {start_t:.2f}; update(); }});
function jump(t) {{ v.currentTime = t; v.play(); }}
const box = document.getElementById('chapters');
const btn = 'cursor:pointer;border:1px solid #555;background:#222;color:#eee;' +
            'border-radius:6px;padding:2px 8px;margin:2px;font-size:12px;';
D.chapters.forEach(c => {{
  const row = document.createElement('div');
  row.style.margin = '3px 0';
  const b = document.createElement('button');
  b.textContent = '▶ ' + c.label; b.setAttribute('style', btn + 'font-weight:600;');
  b.onclick = () => jump(c.t); row.appendChild(b);
  c.corners.forEach(k => {{
    const cb = document.createElement('button');
    cb.textContent = k.label; cb.title = k.title; cb.setAttribute('style', btn);
    cb.onclick = () => jump(k.t); row.appendChild(cb);
  }});
  box.appendChild(row);
}});
update();
</script>
"""
