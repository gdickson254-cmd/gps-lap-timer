"""PostgreSQL storage for ride results.

Each analysed ride is saved as rows in its own database (`lap_timer` on the
local PostgreSQL server): the ride summary, every lap, corner run, segment
split, section pass and start. Saving a ride again replaces its rows in one
transaction, so the database always matches the latest analysis.

Connection details come from LAP_TIMER_DATABASE_URL, which the one-time setup
command (`uv run gps-lap-timer-db-setup`) writes to the git-ignored .env file.
Passwords are never printed or logged.
"""

from __future__ import annotations

import getpass
import json
import os
import re
import secrets
import sys
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg import sql

from gps_lap_timer.analysis import RideResult, none_if_nan, ride_summary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
URL_VAR = "LAP_TIMER_DATABASE_URL"
TEST_URL_VAR = "LAP_TIMER_TEST_DATABASE_URL"
ROLE = "lap_timer"
DATABASES = ("lap_timer", "lap_timer_test")
SCHEMA_VERSION = 3  # 2: rides.gps_source; 3: air temperature

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version     integer PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS rides (
    ride_id              text PRIMARY KEY,          -- fingerprint of the ride file
    file_name            text NOT NULL,
    garmin_activity_id   bigint,
    activity_date        date,                      -- local date of the ride
    start_utc            timestamptz,
    duration_s           double precision,
    distance_m           double precision,
    calories             double precision,          -- Garmin's total
    avg_hr               double precision,
    max_hr               double precision,
    track_name           text,
    line_width_m         double precision,
    lines                jsonb,                     -- where the lines were (lat/lon/heading)
    laps                 integer,
    clean_laps           integer,
    best_lap_s           double precision,
    avg_lap_s            double precision,
    lap_spread_s         double precision,
    ideal_lap_s          double precision,
    food_kcal            double precision,          -- logged in MyFitnessPal that day
    food_carbs_g         double precision,
    food_protein_g       double precision,
    carbs_before_ride_g  double precision,
    day_burned_kcal      double precision,          -- Garmin's whole-day estimate
    analysed_at          timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS rides_track_date ON rides (track_name, activity_date);

CREATE TABLE IF NOT EXISTS laps (
    ride_id     text NOT NULL REFERENCES rides ON DELETE CASCADE,
    lap         integer NOT NULL,
    start_s     double precision,
    end_s       double precision,
    time_s      double precision,
    distance_m  double precision,
    avg_kmh     double precision,
    max_kmh     double precision,
    status      text,                               -- clean / slow / short
    avg_hr      double precision,
    max_hr      double precision,
    kcal        double precision,                   -- estimated share of Garmin's total
    PRIMARY KEY (ride_id, lap)
);

CREATE TABLE IF NOT EXISTS corners (
    ride_id   text NOT NULL REFERENCES rides ON DELETE CASCADE,
    corner    integer NOT NULL,
    label     text,
    turn_deg  double precision,
    lat       double precision,
    lon       double precision,
    PRIMARY KEY (ride_id, corner)
);

CREATE TABLE IF NOT EXISTS corner_runs (
    ride_id    text NOT NULL REFERENCES rides ON DELETE CASCADE,
    lap        integer NOT NULL,
    corner     integer NOT NULL,
    entry_t    double precision,
    exit_t     double precision,
    time_s     double precision,
    entry_kmh  double precision,
    min_kmh    double precision,
    exit_kmh   double precision,
    PRIMARY KEY (ride_id, lap, corner)
);

CREATE TABLE IF NOT EXISTS segment_times (
    ride_id     text NOT NULL REFERENCES rides ON DELETE CASCADE,
    lap         integer NOT NULL,
    segment_no  integer NOT NULL,
    segment     text,
    time_s      double precision,
    PRIMARY KEY (ride_id, lap, segment_no)
);

CREATE TABLE IF NOT EXISTS section_passes (
    ride_id     text NOT NULL REFERENCES rides ON DELETE CASCADE,
    pass        integer NOT NULL,
    start_s     double precision,
    end_s       double precision,
    time_s      double precision,
    distance_m  double precision,
    avg_kmh     double precision,
    max_kmh     double precision,
    PRIMARY KEY (ride_id, pass)
);

CREATE TABLE IF NOT EXISTS starts (
    ride_id          text NOT NULL REFERENCES rides ON DELETE CASCADE,
    start            integer NOT NULL,
    launch_s         double precision,
    stopped_s        double precision,
    to_20mph_s       double precision,
    to_30mph_s       double precision,
    dist_to_30mph_m  double precision,
    top_10s_kmh      double precision,
    holeshot_s       double precision,
    holeshot_kmh     double precision,
    holeshot_m       double precision,
    PRIMARY KEY (ride_id, start)
);

-- Version 2: which GPS the laps came from ("watch" or "gopro+watch").
ALTER TABLE rides ADD COLUMN IF NOT EXISTS gps_source text;

-- Version 3: air temperature (weather history at the track), kept long term:
-- the ride's and each lap's average, plus the hourly readings it came from.
ALTER TABLE rides ADD COLUMN IF NOT EXISTS air_temp_c double precision;
ALTER TABLE rides ADD COLUMN IF NOT EXISTS air_temp_source text;
ALTER TABLE laps ADD COLUMN IF NOT EXISTS air_temp_c double precision;
CREATE TABLE IF NOT EXISTS weather_hourly (
    ride_id   text NOT NULL REFERENCES rides ON DELETE CASCADE,
    time_utc  timestamptz NOT NULL,
    temp_c    double precision,
    PRIMARY KEY (ride_id, time_utc)
);

-- Handy for querying: every lap with its ride's date and track. Columns are
-- listed explicitly and new ones only ever go at the end, because PostgreSQL
-- lets an existing view gain columns there without dropping it.
CREATE OR REPLACE VIEW lap_history AS
SELECT r.track_name, r.activity_date, r.file_name,
       l.ride_id, l.lap, l.start_s, l.end_s, l.time_s, l.distance_m, l.avg_kmh,
       l.max_kmh, l.status, l.avg_hr, l.max_hr, l.kcal,
       r.gps_source,
       l.air_temp_c AS lap_air_temp_c
FROM laps l JOIN rides r USING (ride_id);
"""


# ------------------------------------------------------------------ connection
def database_url(var: str = URL_VAR) -> str | None:
    load_dotenv(ENV_FILE, override=False)
    return os.environ.get(var) or None


def describe(url: str) -> str:
    """'lap_timer on localhost:5432' — never the password."""
    p = urlsplit(url)
    return f"{p.path.lstrip('/')} on {p.hostname}:{p.port or 5432}"


def connect(url: str) -> psycopg.Connection:
    return psycopg.connect(url, connect_timeout=3)


def ensure_schema(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(SCHEMA)
        conn.execute(
            "INSERT INTO schema_version (version) VALUES (%s) ON CONFLICT DO NOTHING",
            (SCHEMA_VERSION,),
        )


# ------------------------------------------------------------------ saving
def garmin_id(file_name: str) -> int | None:
    m = re.search(r"_(\d{6,})\.(zip|fit|gpx)$", file_name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _rows(frame: pd.DataFrame | None, cols: list[str]) -> list[tuple]:
    if frame is None or frame.empty:
        return []
    return [
        tuple(none_if_nan(v) for v in row)
        for row in frame.reindex(columns=cols).itertuples(index=False)
    ]


def _air_temps(
    df: pd.DataFrame, laps: pd.DataFrame, weather: pd.DataFrame | None
) -> tuple[float | None, pd.DataFrame]:
    """The ride's average air temperature and each lap's (°C), from hourly data."""
    laps = laps.copy()
    laps["air_temp_c"] = np.nan
    if weather is None or weather.empty:
        return None, laps
    start = df["time"].iloc[0]
    x = (weather["time_utc"] - start).dt.total_seconds().to_numpy()
    temps = weather["temp_c"].to_numpy(dtype=float)
    t = df["t"].to_numpy()
    at_points = np.interp(t, x, temps)
    for i, lap in laps.iterrows():
        inside = (t >= lap["start_s"]) & (t <= lap["end_s"])
        if inside.any():
            laps.at[i, "air_temp_c"] = float(at_points[inside].mean())
    return float(at_points.mean()), laps


def save_ride(
    conn: psycopg.Connection,
    *,
    ride_id: str,
    file_name: str,
    activity_date: date | None,
    df: pd.DataFrame,
    result: RideResult,
    food: dict[str, Any] | None = None,
    weather: pd.DataFrame | None = None,
    weather_source: str | None = None,
) -> None:
    """Replace everything stored for this ride with `result`, in one transaction.

    `weather` is the hourly air temperature around the ride (time_utc,
    temp_c); the ride's and each lap's average temperature are worked out from
    it, and the readings themselves are stored too.
    """
    summary = {k: none_if_nan(v) for k, v in ride_summary(df, result).items()}
    food = {k: none_if_nan(v) for k, v in (food or {}).items()}
    laps = result.laps.join(result.body.drop(columns=["start_s"], errors="ignore"))
    ride_temp, laps = _air_temps(df, laps, weather)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM rides WHERE ride_id = %s", (ride_id,))
        cur.execute(
            """
            INSERT INTO rides (
                ride_id, file_name, garmin_activity_id, activity_date, start_utc,
                duration_s, distance_m, calories, avg_hr, max_hr, track_name,
                line_width_m, lines, laps, clean_laps, best_lap_s, avg_lap_s,
                lap_spread_s, ideal_lap_s, food_kcal, food_carbs_g, food_protein_g,
                carbs_before_ride_g, day_burned_kcal, gps_source, air_temp_c,
                air_temp_source)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                ride_id,
                file_name,
                garmin_id(file_name),
                activity_date,
                summary["start_utc"],
                summary["duration_s"],
                summary["distance_m"],
                summary["calories"],
                summary["avg_hr"],
                summary["max_hr"],
                summary["track_name"],
                summary["line_width_m"],
                json.dumps(result.lines),
                summary["laps"],
                summary["clean_laps"],
                summary["best_lap_s"],
                summary["avg_lap_s"],
                summary["lap_spread_s"],
                summary["ideal_lap_s"],
                food.get("food_kcal"),
                food.get("food_carbs_g"),
                food.get("food_protein_g"),
                food.get("carbs_before_ride_g"),
                food.get("day_burned_kcal"),
                summary["gps_source"],
                ride_temp,
                weather_source if ride_temp is not None else None,
            ),
        )
        if weather is not None and not weather.empty:
            cur.executemany(
                "INSERT INTO weather_hourly (ride_id, time_utc, temp_c) VALUES (%s, %s, %s)",
                [
                    (ride_id, t.to_pydatetime(), none_if_nan(v))
                    for t, v in zip(weather["time_utc"], weather["temp_c"], strict=True)
                ],
            )
        lap_cols = [
            "lap", "start_s", "end_s", "time_s", "distance_m", "avg_kmh",
            "max_kmh", "status", "avg_hr", "max_hr", "kcal", "air_temp_c",
        ]  # fmt: skip
        cur.executemany(
            f"INSERT INTO laps (ride_id, {', '.join(lap_cols)}) "
            f"VALUES (%s, {', '.join(['%s'] * len(lap_cols))})",
            [(ride_id, *r) for r in _rows(laps, lap_cols)],
        )
        cur.executemany(
            "INSERT INTO corners (ride_id, corner, label, turn_deg, lat, lon) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            [
                (ride_id, c.number, c.label, c.turn_deg, c.lat, c.lon)
                for c in result.corners
            ],
        )
        run_cols = [
            "lap", "corner", "entry_t", "exit_t", "time_s", "entry_kmh",
            "min_kmh", "exit_kmh",
        ]  # fmt: skip
        cur.executemany(
            f"INSERT INTO corner_runs (ride_id, {', '.join(run_cols)}) "
            f"VALUES (%s, {', '.join(['%s'] * len(run_cols))})",
            [(ride_id, *r) for r in _rows(result.corner_runs, run_cols)],
        )
        if result.splits is not None:
            seg_rows = [
                (ride_id, int(lap), k, name, none_if_nan(t))
                for lap, row in result.splits.iterrows()
                for k, (name, t) in enumerate(row.items())
            ]
            cur.executemany(
                "INSERT INTO segment_times (ride_id, lap, segment_no, segment, time_s) "
                "VALUES (%s, %s, %s, %s, %s)",
                seg_rows,
            )
        pass_cols = [
            "pass", "start_s", "end_s", "time_s", "distance_m", "avg_kmh", "max_kmh",
        ]  # fmt: skip
        cur.executemany(
            f"INSERT INTO section_passes (ride_id, {', '.join(pass_cols)}) "
            f"VALUES (%s, {', '.join(['%s'] * len(pass_cols))})",
            [(ride_id, *r) for r in _rows(result.passes, pass_cols)],
        )
        starts = result.starts.rename(
            columns={
                "to_0_s": "to_20mph_s",
                "to_1_s": "to_30mph_s",
                "to_1_m": "dist_to_30mph_m",
            }
        )
        start_cols = [
            "start", "launch_s", "stopped_s", "to_20mph_s", "to_30mph_s",
            "dist_to_30mph_m", "top_10s_kmh", "holeshot_s", "holeshot_kmh",
            "holeshot_m",
        ]  # fmt: skip
        cur.executemany(
            f"INSERT INTO starts (ride_id, {', '.join(start_cols)}) "
            f"VALUES (%s, {', '.join(['%s'] * len(start_cols))})",
            [(ride_id, *r) for r in _rows(starts, start_cols)],
        )


def ride_counts(conn: psycopg.Connection) -> dict[str, int]:
    out = {}
    for table in ("rides", "laps", "corner_runs", "starts"):
        out[table] = conn.execute(
            sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
        ).fetchone()[0]
    return out


# ------------------------------------------------------------------ one-time setup
def _write_env(values: dict[str, str]) -> None:
    """Set these variables in .env, keeping any other lines as they are."""
    lines = (
        ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    )
    kept = [ln for ln in lines if ln.split("=", 1)[0].strip() not in values]
    kept += [f"{k}={v}" for k, v in values.items()]
    ENV_FILE.write_text("\n".join(kept) + "\n", encoding="utf-8")


def setup_main() -> None:
    """Create the lap_timer login and databases (run once, in a terminal).

    Asks for your PostgreSQL admin password (not stored), creates or updates
    the `lap_timer` login with a new random password, creates the `lap_timer`
    and `lap_timer_test` databases if they don't exist (never drops anything),
    writes the connection details to .env, and creates the tables.
    """
    host = os.environ.get("PGHOST", "localhost")
    port = int(os.environ.get("PGPORT", "5432"))
    admin = input("PostgreSQL admin user [postgres]: ").strip() or "postgres"
    admin_pw = getpass.getpass(f"Password for {admin} (not shown, not stored): ")
    role_pw = secrets.token_urlsafe(24)
    try:
        with psycopg.connect(
            host=host, port=port, user=admin, password=admin_pw, dbname="postgres",
            autocommit=True, connect_timeout=5,
        ) as conn:  # fmt: skip
            exists = conn.execute(
                "SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,)
            ).fetchone()
            verb = (
                "ALTER ROLE {} WITH LOGIN PASSWORD {}"
                if exists
                else ("CREATE ROLE {} WITH LOGIN PASSWORD {}")
            )
            conn.execute(
                sql.SQL(verb).format(sql.Identifier(ROLE), sql.Literal(role_pw))
            )
            print(f"{'Updated' if exists else 'Created'} login '{ROLE}'.")
            for db in DATABASES:
                if conn.execute(
                    "SELECT 1 FROM pg_database WHERE datname = %s", (db,)
                ).fetchone():
                    print(f"Database '{db}' already exists: kept as is.")
                    continue
                conn.execute(
                    sql.SQL("CREATE DATABASE {} OWNER {}").format(
                        sql.Identifier(db), sql.Identifier(ROLE)
                    )
                )
                print(f"Created database '{db}'.")
    except psycopg.OperationalError as exc:
        # The message can include the server's reason but never the password.
        sys.exit(f"Couldn't connect as '{admin}': {str(exc).strip().splitlines()[0]}")

    pw = quote(role_pw, safe="")
    urls = {
        URL_VAR: f"postgresql://{ROLE}:{pw}@{host}:{port}/{DATABASES[0]}",
        TEST_URL_VAR: f"postgresql://{ROLE}:{pw}@{host}:{port}/{DATABASES[1]}",
    }
    _write_env(urls)
    print(f"Saved the connection details to {ENV_FILE} (git ignores this file).")
    for url in urls.values():
        with connect(url) as conn:
            ensure_schema(conn)
        print(f"Tables ready in {describe(url)}.")
    print("Done. Restart the app and it will save every ride you open.")
