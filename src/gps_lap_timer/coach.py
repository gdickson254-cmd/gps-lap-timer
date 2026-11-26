"""Plain-English coaching notes, worked out from the lap and corner data.

Everything here is deterministic: each sentence is generated from measured
numbers (no AI service), so it can be checked against the tables in the app.

The lap is split into segments at each corner's entry and exit lines:
    start -> C1 in, C1 (in -> out), C1 out -> C2 in, C2, ..., Cn out -> finish
Your best time in each segment, added up, is the "ideal lap": a lap made only
of pieces you have actually ridden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from gps_lap_timer.corners import Corner
from gps_lap_timer.laps import find_crossings, format_time, gate_at
from gps_lap_timer.units import Units

# Below these, differences are within what 1 Hz GPS can tell apart.
MIN_GAIN_S = 0.2
MIN_SPEED_DIFF_KMH = 2.5


@dataclass
class Segment:
    name: str
    kind: str  # "corner" or "straight"
    corner: int | None  # corner number for corners; the corner *before* a straight


@dataclass
class Insight:
    title: str
    text: str
    gain_s: float = 0.0  # time per lap this could be worth (0 = not a time item)
    kind: str = "tip"  # "summary", "corner", "straight", "trend", "tip"
    details: list[str] = field(default_factory=list)


def segments_for(corners: list[Corner]) -> list[Segment]:
    if not corners:
        return [Segment("Whole lap", "straight", None)]
    segs = [Segment(f"Start → C{corners[0].number}", "straight", None)]
    for k, c in enumerate(corners):
        segs.append(Segment(f"Corner {c.number}", "corner", c.number))
        nxt = f"C{corners[k + 1].number}" if k + 1 < len(corners) else "finish"
        segs.append(Segment(f"C{c.number} → {nxt}", "straight", c.number))
    return segs


def split_marks(
    df: pd.DataFrame, laps: pd.DataFrame, corners: list[Corner], width_m: float = 20.0
) -> pd.DataFrame:
    """Track time at every segment boundary on every lap.

    Columns 0..n: lap start, each corner's entry and exit, lap end. A boundary
    is NaN on a lap where its line wasn't crossed in order.
    """
    gate_idx = [i for c in corners for i in (c.entry_idx, c.exit_idx)]
    crossings = [
        np.array(find_crossings(df, gate_at(df, i, width_m), 2.0)) for i in gate_idx
    ]
    rows = {}
    for lap in laps.itertuples():
        marks = [lap.start_s]
        prev = lap.start_s
        for cr in crossings:
            hit = cr[(cr > prev) & (cr < lap.end_s)]
            if hit.size:
                prev = float(hit[0])
                marks.append(prev)
            else:
                marks.append(np.nan)
        marks.append(lap.end_s)
        rows[lap.lap] = marks
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "lap"
    return out


def split_times(
    df: pd.DataFrame, laps: pd.DataFrame, corners: list[Corner], width_m: float = 20.0
) -> pd.DataFrame:
    """Time of every segment on every lap (rows = laps, columns = segment names).

    A segment is NaN on a lap where one of its lines wasn't crossed in order.
    """
    marks = split_marks(df, laps, corners, width_m)
    times = np.diff(marks.to_numpy(dtype=float), axis=1)
    out = pd.DataFrame(
        times, index=marks.index, columns=[s.name for s in segments_for(corners)]
    )
    out.index.name = "lap"
    return out


def fastest_line(
    df: pd.DataFrame, marks: pd.DataFrame, splits: pd.DataFrame
) -> list[dict]:
    """Your quickest piece of each segment, ready to draw: which lap, how long,
    and the GPS points of that stretch. Together they make your ideal lap's line."""
    t = df["t"].to_numpy()
    pieces = []
    for k, name in enumerate(splits.columns):
        col = splits[name].dropna()
        if col.empty:
            continue
        lap = int(col.idxmin())
        start, end = marks.loc[lap, k], marks.loc[lap, k + 1]
        # Include the points either side so the pieces join up on the map.
        lo = max(int(np.searchsorted(t, start)) - 1, 0)
        hi = min(int(np.searchsorted(t, end)) + 1, len(df))
        pieces.append(
            {
                "segment": name,
                "lap": lap,
                "time_s": float(col.min()),
                "points": df.iloc[lo:hi][["lat", "lon"]].to_numpy().tolist(),
            }
        )
    return pieces


def ideal_lap(splits: pd.DataFrame) -> float | None:
    """Sum of your best time in every segment (None if a segment was never timed)."""
    best = splits.min()
    return None if best.isna().any() else float(best.sum())


def _speed_story(
    row_best: pd.Series, typical: pd.Series, u: Units
) -> tuple[str, list[str]]:
    """Explain a corner from entry / apex / exit speeds: best run vs your typical run."""
    d_in = row_best["entry_kmh"] - typical["entry_kmh"]
    d_min = row_best["min_kmh"] - typical["min_kmh"]
    d_out = row_best["exit_kmh"] - typical["exit_kmh"]

    def mph(kmh: float) -> str:
        return f"{u.speed_from_kmh(kmh):.0f} {u.speed}"

    facts = [
        f"Entry: {mph(typical['entry_kmh'])} usually vs {mph(row_best['entry_kmh'])} on your best",
        f"Slowest point: {mph(typical['min_kmh'])} usually vs {mph(row_best['min_kmh'])}",
        f"Exit: {mph(typical['exit_kmh'])} usually vs {mph(row_best['exit_kmh'])}",
    ]
    big = MIN_SPEED_DIFF_KMH
    if d_min >= big and d_min >= d_in and d_min >= d_out:
        return (
            (
                "You're over-slowing in the middle. On your best run you carried "
                f"{u.speed_from_kmh(d_min):.0f} {u.speed} more through the slowest point. "
                "Brake a touch less, let the bike roll in, and trust the front end."
            ),
            facts,
        )
    if d_out >= big and d_out >= d_in:
        return (
            (
                f"You're losing the drive out: your best run left "
                f"{u.speed_from_kmh(d_out):.0f} {u.speed} faster. Get the bike stood up and "
                "back on the throttle earlier; a tighter entry often sets up a better exit."
            ),
            facts,
        )
    if d_in >= big:
        return (
            (
                f"You're arriving slower: on your best run you came in "
                f"{u.speed_from_kmh(d_in):.0f} {u.speed} quicker. You're probably braking "
                "too early; try braking later and harder, then releasing smoothly."
            ),
            facts,
        )
    return (
        (
            "Your speeds are similar on your best and usual runs, so the difference is "
            "probably the line: a shorter path or using a rut or berm. Note what you did "
            "on the best lap and repeat it."
        ),
        facts,
    )


def coach(
    laps: pd.DataFrame,
    clean: pd.DataFrame,
    corners: list[Corner],
    ctimes: pd.DataFrame,
    splits: pd.DataFrame | None,
    u: Units,
) -> list[Insight]:
    """Build the coaching notes, biggest opportunities first."""
    notes: list[Insight] = []
    if len(clean) < 3:
        return [
            Insight(
                "Not enough laps yet",
                "Ride at least 3 clean laps and the coach can compare them.",
                kind="summary",
            )
        ]

    best = float(clean["time_s"].min())
    avg = float(clean["time_s"].mean())
    best_no = int(clean.loc[clean["time_s"].idxmin(), "lap"])

    # ------------------------------------------------------------ headline
    ideal = ideal_lap(splits) if splits is not None else None
    if ideal is not None and best - ideal >= MIN_GAIN_S:
        notes.append(
            Insight(
                "Your ideal lap",
                f"Stitching together your best time in every part of the track gives a "
                f"{format_time(ideal)} lap, {best - ideal:.1f}s quicker than your best "
                f"({format_time(best)}, lap {best_no}) and {avg - ideal:.1f}s quicker than "
                "your average. You've already ridden every piece of that lap; the job is "
                "putting them together. (Taking the best of many slightly noisy GPS "
                "timings makes this a little optimistic, so treat it as a target.)",
                gain_s=avg - ideal,
                kind="summary",
            )
        )
    else:
        notes.append(
            Insight(
                "Session summary",
                f"Best lap {format_time(best)} (lap {best_no}), average "
                f"{format_time(avg)}: {avg - best:.1f}s between them.",
                gain_s=avg - best,
                kind="summary",
            )
        )

    # ------------------------------------------------------------ corners
    corner_notes: list[Insight] = []
    if not ctimes.empty:
        for c in corners:
            ct = ctimes[ctimes["corner"] == c.number]
            if len(ct) < 3:
                continue
            row_best = ct.loc[ct["time_s"].idxmin()]
            others = ct.drop(index=row_best.name)
            typical = others[["time_s", "entry_kmh", "min_kmh", "exit_kmh"]].median()
            gain = float(ct["time_s"].mean() - row_best["time_s"])
            if gain < MIN_GAIN_S:
                continue
            story, facts = _speed_story(row_best, typical, u)
            spread = float(ct["time_s"].std())
            if spread > 0.5:
                facts.append(
                    f"Your time here varies a lot (±{spread:.1f}s): pick one line and "
                    "repeat it."
                )
            corner_notes.append(
                Insight(
                    f"Corner {c.number} ({c.label}): about {gain:.1f}s a lap",
                    f"Your best run through it was {row_best['time_s']:.1f}s on lap "
                    f"{int(row_best['lap'])}; you average {ct['time_s'].mean():.1f}s. "
                    + story,
                    gain_s=gain,
                    kind="corner",
                    details=facts,
                )
            )

    # ------------------------------------------------------------ straights
    straight_notes: list[Insight] = []
    other_straights: list[tuple[str, float]] = []
    if splits is not None and corners:
        for seg in segments_for(corners):
            if seg.kind != "straight" or seg.name not in splits:
                continue
            col = splits[seg.name].dropna()
            if len(col) < 3:
                continue
            gain = float(col.mean() - col.min())
            if gain < MIN_GAIN_S:
                continue
            # Does a better exit from the previous corner make this straight quicker?
            slope = None
            if seg.corner is not None and not ctimes.empty:
                exits = ctimes[ctimes["corner"] == seg.corner].set_index("lap")[
                    "exit_kmh"
                ]
                both = pd.concat([exits, col], axis=1, join="inner").dropna()
                clear_pattern = (
                    len(both) >= 5
                    and both.iloc[:, 0].std() > 0
                    and float(both.corr().iloc[0, 1]) <= -0.5
                )
                if clear_pattern:
                    fit = np.polyfit(
                        u.speed_from_kmh(both.iloc[:, 0]), both.iloc[:, 1], 1
                    )
                    slope = float(fit[0])
            if slope is None:
                other_straights.append((seg.name, gain))
                continue
            straight_notes.append(
                Insight(
                    f"{seg.name}: about {gain:.1f}s a lap",
                    f"Best {col.min():.1f}s, average {col.mean():.1f}s. Your laps show a "
                    f"clear pattern: every extra 1 {u.speed} out of corner {seg.corner} "
                    f"saved about {abs(slope):.2f}s down this straight. Fix the exit of "
                    f"corner {seg.corner} and this time comes for free.",
                    gain_s=gain,
                    kind="straight",
                )
            )
    ranked = sorted(corner_notes + straight_notes, key=lambda n: n.gain_s, reverse=True)
    notes.extend(ranked)
    # Straights with no clear cause: one combined, least-specific note, so it goes last.
    if other_straights:
        total = sum(g for _, g in other_straights)
        parts = ", ".join(f"{name} {g:.1f}s" for name, g in other_straights)
        notes.append(
            Insight(
                f"Other straights: about {total:.1f}s a lap",
                f"{parts}. No single cause shows in the data. On a straight the bike "
                "does the work, so this time usually comes from how you leave the "
                "corner before: get stood up, pick the smoothest line, and stay on "
                "the throttle over the bumps.",
                gain_s=total,
                kind="straight",
            )
        )

    # ------------------------------------------------------------ session trends
    ordered = clean.sort_values("lap")
    n = len(ordered)
    if n >= 6:
        third = max(2, n // 3)
        early = float(ordered["time_s"].head(third).mean())
        late = float(ordered["time_s"].tail(third).mean())
        if late - early >= 1.0:
            notes.append(
                Insight(
                    "You slowed down late in the session",
                    f"Your last {third} clean laps averaged {late - early:.1f}s slower than "
                    f"your first {third}. That's usually fatigue or a track that's getting "
                    "rough. Shorter motos with a rest between them may give you more fast "
                    "laps.",
                    kind="trend",
                )
            )
        elif early - late >= 1.0:
            notes.append(
                Insight(
                    "You got faster as the session went on",
                    f"Your last {third} clean laps averaged {early - late:.1f}s quicker than "
                    f"your first {third}. A longer warm-up before you push could help you "
                    "get there sooner.",
                    kind="trend",
                )
            )

    spread = float(clean["time_s"].std())
    if spread <= 1.0:
        notes.append(
            Insight(
                "Consistency is a strength",
                f"Your clean laps were within ±{spread:.1f}s of each other. Since you "
                "can repeat a lap, work on one corner at a time.",
                kind="trend",
            )
        )
    elif spread >= 2.5:
        notes.append(
            Insight(
                "Lap times are spread out",
                f"Your clean laps varied by ±{spread:.1f}s. Before chasing speed, aim for "
                "laps within a second of each other; consistent laps make the faster "
                "lines easy to see in the data.",
                kind="trend",
            )
        )

    flagged = len(laps) - len(clean)
    if flagged:
        notes.append(
            Insight(
                f"{flagged} lap{'s' if flagged > 1 else ''} not counted",
                "Laps flagged as stops or short (pit stops, crashes, cut-throughs) are "
                "left out of every comparison above.",
                kind="tip",
            )
        )

    notes.append(
        Insight(
            "How sure is this?",
            "Your watch records once a second, so differences under about 0.2s or "
            f"{u.speed_from_kmh(MIN_SPEED_DIFF_KMH):.0f} {u.speed} are left out. The "
            "advice is a starting point; how a corner felt still counts.",
            kind="tip",
        )
    )
    return notes
