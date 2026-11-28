"""Display units. Everything is computed in metres, seconds and km/h; this only
converts for display."""

from __future__ import annotations

from dataclasses import dataclass

M_PER_FT = 0.3048
M_PER_MI = 1609.344
KMH_PER_MPH = 1.609344


@dataclass(frozen=True)
class Units:
    name: str
    speed: str  # "mph" / "km/h"
    short: str  # lap lengths: "ft" / "m"
    long: str  # activity totals: "mi" / "km"
    _per_kmh: float
    _short_per_m: float
    _long_per_m: float

    def speed_from_kmh(self, kmh):
        return kmh * self._per_kmh

    def short_from_m(self, metres):
        return metres * self._short_per_m

    def long_from_m(self, metres):
        return metres * self._long_per_m

    def m_from_short(self, value: float) -> float:
        return value / self._short_per_m

    @property
    def temp(self) -> str:
        return "°F" if self.speed == "mph" else "°C"

    def temp_from_c(self, celsius):
        return celsius * 9 / 5 + 32 if self.speed == "mph" else celsius


US = Units(
    "US (mph, ft, mi)", "mph", "ft", "mi", 1 / KMH_PER_MPH, 1 / M_PER_FT, 1 / M_PER_MI
)
METRIC = Units("Metric (km/h, m, km)", "km/h", "m", "km", 1.0, 1.0, 1 / 1000)
ALL = (US, METRIC)
