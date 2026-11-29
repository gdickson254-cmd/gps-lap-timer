"""Which gear you're in, worked out from the engine sound in the GoPro audio.

Nothing on the bike records the gear. But the camera hears the engine: a
single-cylinder two-stroke fires once per revolution, so its sound is a set of
evenly spaced tones whose spacing is the engine speed (rpm / 60 Hz). Ground
speed comes from the GoPro's GPS. In any one gear, speed / rpm is fixed by the
gearing, so matching that ratio to the bike's gear table gives the gear.

The gear table belongs to the bike (it only changes with sprockets or tyre
size). It was measured from session 4's audio: two clear clusters, which the
rider identified as 2nd and 3rd. The other gears are estimated from typical
close-ratio steps and marked as such.

Unreliable moments are left blank rather than guessed: in the air (the rear
wheel spins free), at walking pace, while the clutch slips or the engine can't
be heard over wind or other bikes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "engine"

SAMPLE_RATE = 8000  # Hz: the engine's harmonics are all well under 1 kHz
WINDOW_S = 1.0  # analysis window (≈1 Hz resolution)
HOP_S = 0.25  # one reading every quarter second
F_LO, F_HI = 25.0, 170.0  # firing rate searched: ~1,500 .. ~10,200 rpm
HARMONICS = 8
BAND = (90.0, 900.0)  # where the harmonics stand out of wind noise
MAX_JUMP = 0.22  # biggest rpm change between readings (a shift is ~15 %)
JUMP_COST = 0.6  # tracking penalty for a full MAX_JUMP change

MIN_KMH = 15.0  # slower than this, the clutch is usually in or slipping
MIN_STRENGTH = 2.0  # how clearly the engine stands out of the noise
TOLERANCE = 0.06  # speed/rpm must be within 6 % of a gear's ratio
HOLD_S = 1.5  # keep showing the last gear through short unreadable gaps
MIN_RUN_S = 0.75  # a gear must last this long to count (filters flicker)


@dataclass(frozen=True)
class Bike:
    name: str
    strokes: int  # 2: fires every revolution; 4: every second one
    # km/h per 1000 rpm in each gear: only gears actually measured from a ride.
    # (Guessed ratios caused false readings: with the clutch pulled the revs
    # drop while the bike rolls on, which looks like a taller gear.)
    gears: dict[int, float]

    def firing_to_rpm(self, hz: np.ndarray) -> np.ndarray:
        return hz * 60.0 * (self.strokes / 2)


# 2003 Honda CR250R, 13/51 sprockets: 2nd and 3rd measured from session 4 at
# Bluff Creek. Add 1st, 4th and 5th once a ride shows them clearly.
CR250R = Bike(name="2003 Honda CR250R (13/51)", strokes=2, gears={2: 9.15, 3: 11.0})
BIKE = CR250R


# ------------------------------------------------------------------ audio
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def read_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray | None:
    """A video's sound as mono samples at `sr`, or None without ffmpeg/audio."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    cmd = [exe, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1"]
    cmd += ["-ar", str(sr), "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True, timeout=900)
    except (subprocess.SubprocessError, OSError):
        return None
    x = np.frombuffer(out.stdout, dtype=np.int16).astype(np.float32)
    return x if len(x) > sr * WINDOW_S else None


# ------------------------------------------------------------------ engine speed
def _candidates() -> np.ndarray:
    # log-spaced, so a given percentage change is the same number of steps
    return np.exp(np.arange(np.log(F_LO), np.log(F_HI), 0.004))


def engine_speed(
    x: np.ndarray, sr: int = SAMPLE_RATE, bike: Bike = BIKE
) -> pd.DataFrame:
    """Engine rpm every HOP_S seconds: video_t, rpm, strength.

    Each window's spectrum is scored for every candidate firing rate by how
    strongly its harmonics stand out (minus the half-way points between them,
    so half the true rate can't win). Then the most likely smooth path through
    those scores is followed (rpm can't jump more than MAX_JUMP per reading),
    which removes most single-reading glitches.
    """
    n, h = int(WINDOW_S * sr), int(HOP_S * sr)
    cols = ["video_t", "rpm", "strength"]
    if len(x) < n:
        return pd.DataFrame(columns=cols)
    nfft = 1 << 15
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    cand = _candidates()
    win = np.hanning(n).astype(np.float32)
    starts = np.arange(0, len(x) - n, h)
    kern = np.ones(401) / 401
    # where each harmonic (and each half-way point) falls on the spectrum grid
    teeth = []
    for k in range(1, HARMONICS + 1):
        fk, fh = cand * k, cand * (k - 0.5)
        inb = (fk >= BAND[0]) & (fk <= BAND[1])
        teeth.append((fk, fh, inb))
    count = np.maximum(sum(t[2].astype(int) for t in teeth), 1)

    scores = np.empty((len(starts), len(cand)), dtype=np.float32)
    for row, s in enumerate(starts):
        mag = np.log1p(np.abs(np.fft.rfft(x[s : s + n] * win, nfft)))
        mag = mag - np.convolve(mag, kern, mode="same")  # flatten the noise floor
        sc = np.zeros(len(cand))
        for fk, fh, inb in teeth:
            sc += inb * (np.interp(fk, freqs, mag) - np.interp(fh, freqs, mag))
        scores[row] = sc / count

    # standardise each reading, so strength means "stands out of this moment's noise"
    mu = scores.mean(axis=1, keepdims=True)
    sd = scores.std(axis=1, keepdims=True) + 1e-9
    z = (scores - mu) / sd

    # best smooth path (Viterbi): z-score gained minus a cost for each change
    step = 0.004
    w = round(np.log1p(MAX_JUMP) / step)
    offsets = np.arange(-w, w + 1)
    cost = JUMP_COST * np.abs(offsets) / w
    total = z[0].astype(float)
    back = np.zeros(z.shape, dtype=np.int32)
    idx = np.arange(len(cand))
    for row in range(1, len(z)):
        best = np.full(len(cand), -np.inf)
        arg = np.zeros(len(cand), dtype=np.int32)
        for off, c in zip(offsets, cost, strict=True):
            src = idx - off
            valid = (src >= 0) & (src < len(cand))
            val = np.full(len(cand), -np.inf)
            val[valid] = total[src[valid]] - c
            better = val > best
            best[better] = val[better]
            arg[better] = src[better]
        total = best + z[row]
        back[row] = arg
    path = np.empty(len(z), dtype=np.int32)
    path[-1] = int(np.argmax(total))
    for row in range(len(z) - 1, 0, -1):
        path[row - 1] = back[row, path[row]]

    t = (starts + n / 2) / sr
    return pd.DataFrame(
        {
            "video_t": np.round(t, 3),
            "rpm": np.round(bike.firing_to_rpm(cand[path])),
            "strength": np.round(z[np.arange(len(z)), path], 2),
        }
    )


def engine_for_video(path: Path) -> pd.DataFrame | None:
    """Engine speed for a local video, cached on disk (it takes a minute or so
    for a long video). None if the sound can't be read."""
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime}".encode())
    cache = CACHE_DIR / f"{path.stem}-{key.hexdigest()[:12]}.json.gz"
    if cache.exists():
        try:
            return pd.DataFrame(json.loads(gzip.decompress(cache.read_bytes())))
        except (OSError, ValueError):
            pass
    x = read_audio(path)
    if x is None:
        return None
    engine = engine_speed(x)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(engine.to_dict("list")).encode()))
    tmp.replace(cache)
    return engine


# ------------------------------------------------------------------ gears
def gear_of_ratio(ratio: np.ndarray, bike: Bike = BIKE) -> np.ndarray:
    """Nearest gear for each km/h-per-1000-rpm ratio; 0 if none is close enough."""
    nums = np.array(sorted(bike.gears))
    logs = np.log([bike.gears[g] for g in nums])
    r = np.log(np.asarray(ratio, dtype=float))
    dist = np.abs(r[:, None] - logs[None, :])
    best = np.argmin(dist, axis=1)
    ok = np.isfinite(r) & (dist[np.arange(len(r)), best] <= np.log1p(TOLERANCE))
    return np.where(ok, nums[best], 0)


def _runs(a: np.ndarray):
    """(start, end, value) of each run of equal values."""
    if len(a) == 0:
        return
    edges = np.flatnonzero(np.diff(a)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(a)]
    for s, e in zip(starts, ends, strict=True):
        yield s, e, a[s]


def gear_track(
    engine: pd.DataFrame,
    gps: pd.DataFrame,
    airtime: pd.DataFrame | None = None,
    bike: Bike = BIKE,
) -> pd.DataFrame:
    """Gear at each engine reading: video_t, rpm, kmh, gear (0 = unknown)."""
    cols = ["video_t", "rpm", "kmh", "gear"]
    if engine is None or engine.empty or gps.empty:
        return pd.DataFrame(columns=cols)
    t = engine["video_t"].to_numpy(float)
    rpm = engine["rpm"].to_numpy(float)
    kmh = np.interp(t, gps["video_t"], gps["speed_ms"].to_numpy(float) * 3.6)
    gear = gear_of_ratio(kmh / np.maximum(rpm, 1) * 1000, bike)
    readable = (kmh >= MIN_KMH) & (engine["strength"].to_numpy(float) >= MIN_STRENGTH)
    if airtime is not None and not airtime.empty:
        for a in airtime.itertuples():
            # in the air, and the moment of landing, the wheel speed is meaningless
            readable &= ~((t >= a.video_t - 0.5) & (t <= a.video_t + a.air_s + 1.0))
    gear = np.where(readable, gear, 0)

    # drop flickers: a gear has to last MIN_RUN_S to count
    min_run = max(1, round(MIN_RUN_S / HOP_S))
    for s, e, g in list(_runs(gear)):
        if g and e - s < min_run:
            gear[s:e] = 0
    # bridge short unreadable gaps with the gear on either side (if the same),
    # otherwise hold the previous gear briefly
    hold = round(HOLD_S / HOP_S)
    out = gear.copy()
    runs = list(_runs(gear))
    for i, (s, e, g) in enumerate(runs):
        if g or i == 0:
            continue
        before = runs[i - 1][2]
        after = runs[i + 1][2] if i + 1 < len(runs) else 0
        if before and (before == after and e - s <= 2 * hold):
            out[s:e] = before
        elif before:
            out[s : min(e, s + hold)] = before
    return pd.DataFrame(
        {"video_t": t, "rpm": rpm, "kmh": np.round(kmh, 1), "gear": out}
    )


def ordinal(g: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(g, f"{g}th")
