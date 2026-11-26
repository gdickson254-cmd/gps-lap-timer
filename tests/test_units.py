import pytest

from gps_lap_timer.units import METRIC, US


def test_us_conversions():
    assert US.speed_from_kmh(100) == pytest.approx(62.137, abs=0.001)
    assert US.short_from_m(100) == pytest.approx(328.084, abs=0.001)
    assert US.long_from_m(1609.344) == pytest.approx(1.0)
    assert US.m_from_short(65) == pytest.approx(19.81, abs=0.01)


def test_metric_is_unchanged():
    assert METRIC.speed_from_kmh(50) == 50
    assert METRIC.short_from_m(805) == 805
    assert METRIC.long_from_m(14380) == pytest.approx(14.38)
