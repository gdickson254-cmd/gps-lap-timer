"""Air temperature from weather history: lookup, privacy, caching, demo mode.

Uses a fake weather service; nothing here touches the network.
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from test_video import ride_at

from gps_lap_timer import weather
from gps_lap_timer.units import METRIC, US


class FakeResponse:
    status_code = 200

    def __init__(self, day: str):
        hours = [f"{day}T{h:02d}:00" for h in range(24)]
        self._json = {
            "hourly": {"time": hours, "temperature_2m": [float(h) for h in range(24)]}
        }

    def json(self):
        return self._json


@pytest.fixture
def fake_service(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, params, timeout, headers):
        calls.append({"url": url, **params})
        return FakeResponse(params["start_date"])

    monkeypatch.setattr(weather.requests, "get", fake_get)
    monkeypatch.setenv("GPS_LAP_TIMER_WEATHER_CACHE", str(tmp_path / "w.json"))
    monkeypatch.delenv("GPS_LAP_TIMER_WEATHER", raising=False)
    monkeypatch.delenv("GPS_LAP_TIMER_DEMO", raising=False)
    return calls


def test_temperature_follows_the_hour_and_is_looked_up_once(fake_service):
    # Ride from 19:55 UTC: the fake day reads h °C at hour h, so ~20 °C.
    ride = ride_at(datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC), laps=3)
    temps = weather.ride_temperature(ride)
    assert temps.iloc[0] == pytest.approx(19 + 55 / 60, abs=0.01)
    assert temps.iloc[-1] > temps.iloc[0]  # warming through the hour, in this fake
    assert len(fake_service) == 1
    # Privacy: only a rounded position and the date go to the service.
    sent = fake_service[0]
    assert sent["latitude"] == f"{ride['lat'].median():.2f}"
    assert set(sent) == {
        "url", "latitude", "longitude", "start_date", "end_date", "hourly", "timezone",
    }  # fmt: skip
    # Second time: from the cache, no lookup.
    weather.ride_temperature(ride)
    assert len(fake_service) == 1


def test_no_lookups_in_the_demo_or_when_switched_off(fake_service, monkeypatch):
    ride = ride_at(datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC), laps=2)
    monkeypatch.setenv("GPS_LAP_TIMER_DEMO", "1")
    assert weather.ride_temperature(ride) is None
    monkeypatch.delenv("GPS_LAP_TIMER_DEMO")
    monkeypatch.setenv("GPS_LAP_TIMER_WEATHER", "off")
    assert weather.ride_temperature(ride) is None
    assert fake_service == []


def test_service_down_means_no_temperature(tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise weather.requests.ConnectionError("offline")

    monkeypatch.setattr(weather.requests, "get", broken)
    monkeypatch.setenv("GPS_LAP_TIMER_WEATHER_CACHE", str(tmp_path / "w.json"))
    monkeypatch.delenv("GPS_LAP_TIMER_WEATHER", raising=False)
    ride = ride_at(datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC), laps=2)
    assert weather.ride_temperature(ride) is None
    assert not (tmp_path / "w.json").exists()  # nothing cached from a failure


def test_temperature_units():
    assert US.temp == "°F" and US.temp_from_c(10) == pytest.approx(50)
    assert METRIC.temp == "°C" and METRIC.temp_from_c(10) == 10


def test_temperature_reaches_the_video_overlay(tmp_path):
    from test_corners import timed
    from test_video import write_gopro_mp4

    from gps_lap_timer.gopro import read_video
    from gps_lap_timer.videoplayer import build_timeline, player_html

    start = datetime(2026, 11, 15, 19, 55, 0, tzinfo=UTC)
    ride = ride_at(start)
    write_gopro_mp4(tmp_path / "v.mp4", start, ride)
    v = read_video(tmp_path / "v.mp4")
    laps, _ = timed(ride)
    temp_c = pd.Series(np.full(len(ride), 10.0), index=ride.index)
    tl = build_timeline(ride, laps, pd.DataFrame(), [], v, 0.0, US, temp_c)
    assert tl["tempUnit"] == "°F"
    assert {t for t in tl["temp"] if t is not None} == {50}
    assert 'id="temp"' in player_html("http://127.0.0.1:1/v/x", tl)
    none = build_timeline(ride, laps, pd.DataFrame(), [], v, 0.0, US)
    assert none["temp"] is None
