"""Download GPS activities from Garmin Connect into the activities folder.

Uses the login tokens saved by the garmin-connect project (`uv run fit login-garmin`),
by default in ~/.garminconnect (override with GARMINTOKENS). No password is needed
or stored here. Garmin Connect has no official personal API; this uses the
unofficial `garminconnect` library, so it is deliberately slow and polite.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

DEFAULT_TOKENS = Path.home() / ".garminconnect"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACTIVITIES = Path(
    os.environ.get("GPS_LAP_TIMER_ACTIVITIES", PROJECT_ROOT / "activities")
)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:40] or "activity"


def filename_for(activity: dict[str, Any]) -> str:
    """e.g. 2026-11-15_running_County-Running_12345678901.zip"""
    day = (activity.get("startTimeLocal") or "")[:10] or "unknown-date"
    kind = (activity.get("activityType") or {}).get("typeKey") or "activity"
    name = _slug(activity.get("activityName") or "")
    return f"{day}_{kind}_{name}_{activity['activityId']}.zip"


def already_downloaded(folder: Path, activity_id: int | str) -> bool:
    return any(folder.glob(f"*_{activity_id}.*"))


def with_gps(
    activities: Iterable[dict[str, Any]], types: set[str] | None
) -> list[dict]:
    """Keep activities that have a GPS track (and match `types`, if given)."""
    keep = []
    for a in activities:
        if not a.get("hasPolyline"):
            continue
        kind = (a.get("activityType") or {}).get("typeKey")
        if types and kind not in types:
            continue
        keep.append(a)
    return keep


def download_all(
    activities: list[dict[str, Any]],
    folder: Path,
    download: Callable[[str], bytes],
    pause_s: float = 1.0,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Download each activity's original file; never overwrites existing files."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, a in enumerate(activities, 1):
        aid = a["activityId"]
        if already_downloaded(folder, aid):
            log(f"[{i}/{len(activities)}] already have {aid}")
            continue
        data = download(str(aid))
        path = folder / filename_for(a)
        with open(path, "xb") as f:  # "x": fail rather than overwrite
            f.write(data)
        saved.append(path)
        log(f"[{i}/{len(activities)}] saved {path.name}")
        if pause_s:
            time.sleep(pause_s)
    return saved


def connect(tokens: Path):
    from garminconnect import Garmin, GarminConnectAuthenticationError

    if not tokens.exists():
        sys.exit(
            f"No Garmin login tokens at {tokens}. Log in once with the garmin-connect "
            "project: cd C:\\Projects\\garmin-connect; uv run fit login-garmin"
        )
    api = Garmin()
    try:
        api.login(str(tokens))
    except GarminConnectAuthenticationError:
        sys.exit("Garmin token login failed. Re-run `uv run fit login-garmin` there.")
    return api


def fetch_recent(
    dest: Path,
    days: int = 30,
    types: set[str] | None = None,
    tokens: Path | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> list[Path]:
    """Download GPS activities from the last `days` days into `dest` (new ones only)."""
    from garminconnect import Garmin

    api = connect(tokens or Path(os.environ.get("GARMINTOKENS", DEFAULT_TOKENS)))
    end = date.today()
    start = end - timedelta(days=days)
    listed = api.get_activities_by_date(start.isoformat(), end.isoformat()) or []
    todo = [
        a
        for a in with_gps(listed, types)
        if not already_downloaded(dest, a["activityId"])
    ]
    return download_all(
        todo,
        dest,
        lambda aid: api.download_activity(aid, Garmin.ActivityDownloadFormat.ORIGINAL),
        log=log,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="gps-lap-timer-fetch",
        description="Download GPS activities from Garmin Connect for lap timing.",
    )
    p.add_argument("--days", type=int, default=30, help="how far back (default 30)")
    p.add_argument(
        "--type",
        action="append",
        dest="types",
        help="activity type to include, e.g. walking, running (repeatable; default all)",
    )
    p.add_argument("--limit", type=int, help="download at most this many")
    p.add_argument("--dest", type=Path, default=DEFAULT_ACTIVITIES)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path(os.environ.get("GARMINTOKENS", DEFAULT_TOKENS)),
    )
    args = p.parse_args(argv)

    from garminconnect import Garmin, GarminConnectTooManyRequestsError

    api = connect(args.tokens)
    end = date.today()
    start = end - timedelta(days=args.days)
    listed = api.get_activities_by_date(start.isoformat(), end.isoformat()) or []
    todo = with_gps(listed, set(args.types) if args.types else None)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(listed)} activities {start}..{end}; {len(todo)} with GPS to fetch.")
    try:
        saved = download_all(
            todo,
            args.dest,
            lambda aid: api.download_activity(
                aid, Garmin.ActivityDownloadFormat.ORIGINAL
            ),
        )
    except GarminConnectTooManyRequestsError:
        sys.exit("Garmin rate limit hit; files so far are saved. Try again later.")
    print(f"Done: {len(saved)} new file(s) in {args.dest}")


if __name__ == "__main__":
    main()
