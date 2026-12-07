"""Business products derived from predicted WRF maps: site time series, area hazard alerts and frost probability.

All functions take maps in the model layout: ``(4, 70, 35)`` or ``(n, 4, 70, 35)`` with channels ``rh`` (%),
``t`` (K), ``u`` and ``v`` (m/s); row 0 is the south.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from service.core.grid import LAT_RANGE, LON_RANGE, VARIABLES, StaticGrid

RH, T, U, V = (VARIABLES.index(name) for name in ("rh", "t", "u", "v"))
KELVIN = 273.15
KM_PER_DEGREE_LAT = 110.57
KM_PER_DEGREE_LON_EQUATOR = 111.32
MAGNUS_A, MAGNUS_B = 17.62, 243.12
LEVEL_BANDS: tuple[tuple[float, str], ...] = ((30.0, "high"), (10.0, "moderate"), (0.0, "low"))
ALERT_RULES = (
    "Each hazard counts the considered pixels beyond its threshold: frost T < frost_c, strong wind speed > wind_ms, "
    "very dry air RH < dry_rh. area_pct is that count over the considered pixels (all 2450, or those at or below "
    "max_elevation_m). The level of an hour comes from its largest area_pct: none = no pixel, low = under 10 %, "
    "moderate = 10 % to under 30 %, high = 30 % or more. overall_level is the highest level of all hours."
)
# Frost probability: the calibration file of the bundle and the probability from which a pixel counts as frost.
FROST_CALIBRATION_FILE = "frost_sigma.json"
FROST_DECISION_P = 0.5
FROST_METHOD = "gaussian"
FROST_LAYOUT = "single"
_ERFC = np.frompyfunc(math.erfc, 1, 1)


@dataclass(frozen=True)
class Pixel:
    """A WRF pixel with its coordinates and terrain height.

    Attributes:
        row: WRF row (0 = south).
        col: WRF column (0 = west).
        lat: Latitude of the pixel centre, in degrees.
        lon: Longitude of the pixel centre, in degrees.
        elevation_m: Terrain height in metres.
    """

    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float


@dataclass(frozen=True)
class SiteConditions:
    """Weather at one pixel for one valid time.

    Attributes:
        t_k: Temperature in kelvin.
        t_c: Temperature in °C.
        rh: Relative humidity in percent.
        dew_point_c: Dew point in °C (Magnus formula).
        wind_speed_ms: Wind speed in m/s.
        wind_direction_deg: Meteorological wind direction (where the wind blows from, clockwise from north), in
            degrees in [0, 360).
        u: West-to-east wind component in m/s.
        v: South-to-north wind component in m/s.
    """

    t_k: float
    t_c: float
    rh: float
    dew_point_c: float
    wind_speed_ms: float
    wind_direction_deg: float
    u: float
    v: float


@dataclass(frozen=True)
class AlertThresholds:
    """Thresholds of the three hazards.

    Attributes:
        frost_c: Frost when the temperature is below this value, in °C.
        wind_ms: Strong wind when the speed is above this value, in m/s.
        dry_rh: Very dry air when the relative humidity is below this value, in percent.
        max_elevation_m: Only pixels at or below this terrain height (metres) are considered; None considers all.
    """

    frost_c: float
    wind_ms: float
    dry_rh: float
    max_elevation_m: float | None


@dataclass(frozen=True)
class Hazard:
    """Extent of one hazard and its most extreme pixel.

    Attributes:
        pixels: Number of considered pixels beyond the threshold.
        area_pct: ``pixels`` as a percentage of the considered pixels.
        worst: The affected pixel with the most extreme value, or None when no pixel is affected.
        worst_value: Value at ``worst`` in the hazard's unit (°C for frost, m/s for strong wind, percent for dry
            air), or None when no pixel is affected.
    """

    pixels: int
    area_pct: float
    worst: Pixel | None
    worst_value: float | None


@dataclass(frozen=True)
class HourAlerts:
    """The three hazards of one valid time and the resulting level.

    Attributes:
        level: Alert level of the hour, among ``none``, ``low``, ``moderate`` and ``high`` (rules in
            ``ALERT_RULES``).
        frost: Temperature below ``frost_c``.
        strong_wind: Wind speed above ``wind_ms``.
        dry_air: Relative humidity below ``dry_rh``.
    """

    level: str
    frost: Hazard
    strong_wind: Hazard
    dry_air: Hazard


def pixel_at(grid: StaticGrid, row: int, col: int) -> Pixel:
    """Describe a WRF pixel.

    Args:
        grid: The static grid.
        row: WRF row (0 = south).
        col: WRF column (0 = west).

    Returns:
        The pixel with its latitude, longitude and elevation.
    """
    return Pixel(row=row, col=col, lat=float(grid.wrf_lats[row]), lon=float(grid.wrf_lons[col]),
                 elevation_m=float(grid.dem[row, col]))


def distance_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    """Approximate distance between two nearby points (equirectangular projection).

    Args:
        lat_a: Latitude of the first point (degrees).
        lon_a: Longitude of the first point (degrees).
        lat_b: Latitude of the second point (degrees).
        lon_b: Longitude of the second point (degrees).

    Returns:
        Distance in kilometres.
    """
    dy = (lat_b - lat_a) * KM_PER_DEGREE_LAT
    dx = (lon_b - lon_a) * KM_PER_DEGREE_LON_EQUATOR * np.cos(np.radians((lat_a + lat_b) / 2))
    return float(np.hypot(dx, dy))


def nearest_pixel(grid: StaticGrid, lat: float, lon: float) -> Pixel:
    """Find the WRF pixel closest to a coordinate inside the domain.

    Args:
        grid: The static grid.
        lat: Latitude in degrees.
        lon: Longitude in degrees.

    Returns:
        The nearest pixel.

    Raises:
        ValueError: If the coordinate lies outside ``LAT_RANGE`` x ``LON_RANGE`` (half a pixel beyond the outer pixel
            centres); the request schemas reject such coordinates before they get here.
    """
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        raise ValueError(f"({lat}, {lon}) is outside the model domain: latitude {LAT_RANGE[0]} to {LAT_RANGE[1]}, "
                         f"longitude {LON_RANGE[0]} to {LON_RANGE[1]}")
    row = int(np.abs(grid.wrf_lats - lat).argmin())
    col = int(np.abs(grid.wrf_lons - lon).argmin())
    return pixel_at(grid, row, col)


def wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Wind speed from its components.

    Args:
        u: West-to-east component (m/s).
        v: South-to-north component (m/s).

    Returns:
        Speed in m/s.
    """
    return np.hypot(u, v)


def wind_direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Meteorological wind direction: where the wind blows from, clockwise from north.

    Args:
        u: West-to-east component (m/s).
        v: South-to-north component (m/s).

    Returns:
        Direction in degrees, in [0, 360).
    """
    return np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)


def dew_point_c(t_k: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Dew point from temperature and relative humidity (Magnus formula).

    Args:
        t_k: Temperature in kelvin.
        rh: Relative humidity in percent (values below 0.1 % are treated as 0.1 %).

    Returns:
        Dew point in °C.
    """
    t_c = t_k - KELVIN
    gamma = np.log(np.maximum(rh, 0.1) / 100.0) + MAGNUS_A * t_c / (MAGNUS_B + t_c)
    return MAGNUS_B * gamma / (MAGNUS_A - gamma)


def site_conditions(fields: np.ndarray, row: int, col: int) -> list[SiteConditions]:
    """Time series of site weather at one pixel.

    Args:
        fields: Predicted maps, shape (n, 4, 70, 35).
        row: WRF row.
        col: WRF column.

    Returns:
        One entry per valid time, in the order of ``fields``.
    """
    values = fields[:, :, row, col].astype(np.float64)
    rh, t, u, v = values[:, RH], values[:, T], values[:, U], values[:, V]
    speed, direction, dew = wind_speed(u, v), wind_direction(u, v), dew_point_c(t, rh)
    return [
        SiteConditions(t_k=t[i], t_c=t[i] - KELVIN, rh=rh[i], dew_point_c=dew[i], wind_speed_ms=speed[i],
                       wind_direction_deg=direction[i], u=u[i], v=v[i])
        for i in range(len(values))
    ]


def considered_mask(grid: StaticGrid, max_elevation_m: float | None) -> np.ndarray:
    """Pixels taken into account by the alerts.

    Args:
        grid: The static grid.
        max_elevation_m: Upper terrain height, or None for every pixel.

    Returns:
        Boolean mask of shape (70, 35).
    """
    if max_elevation_m is None:
        return np.ones(grid.dem.shape, dtype=bool)
    return grid.dem <= max_elevation_m


def hazard(values: np.ndarray, affected: np.ndarray, considered: np.ndarray, grid: StaticGrid,
           worst_is_min: bool) -> Hazard:
    """Measure one hazard on one map.

    Args:
        values: The map that defines the hazard (70, 35), in the unit reported for the worst pixel.
        affected: Boolean mask of the pixels beyond the threshold, already restricted to the considered pixels.
        considered: Boolean mask of the pixels taken into account.
        grid: The static grid.
        worst_is_min: True when the most extreme value is the lowest (frost, dry air), False for the highest.

    Returns:
        Pixel count, share of the considered area and the most extreme affected pixel.
    """
    count = int(affected.sum())
    area = 100.0 * count / int(considered.sum())
    if count == 0:
        return Hazard(pixels=0, area_pct=0.0, worst=None, worst_value=None)
    masked = np.where(affected, values, np.inf if worst_is_min else -np.inf)
    flat = int(masked.argmin() if worst_is_min else masked.argmax())
    row, col = np.unravel_index(flat, values.shape)
    return Hazard(pixels=count, area_pct=area, worst=pixel_at(grid, int(row), int(col)),
                  worst_value=float(values[row, col]))


def alert_level(area_pcts: list[float]) -> str:
    """Turn hazard extents into one level (rules in ``ALERT_RULES``).

    Args:
        area_pcts: Affected share of the area of each hazard, in percent.

    Returns:
        ``none``, ``low``, ``moderate`` or ``high``.
    """
    largest = max(area_pcts)
    if largest <= 0.0:
        return "none"
    return next(level for floor, level in LEVEL_BANDS if largest >= floor)


def hour_alerts(fields: np.ndarray, grid: StaticGrid, thresholds: AlertThresholds) -> HourAlerts:
    """Frost, strong wind and dry air over the domain for one valid time.

    Args:
        fields: Predicted maps of one hour, shape (4, 70, 35).
        grid: The static grid.
        thresholds: The hazard thresholds.

    Returns:
        The three hazards and the level of the hour.

    Raises:
        ValueError: If no pixel lies at or below ``thresholds.max_elevation_m``.
    """
    considered = considered_mask(grid, thresholds.max_elevation_m)
    if not considered.any():
        raise ValueError(f"No pixel lies at or below {thresholds.max_elevation_m} m")
    t_c = fields[T].astype(np.float64) - KELVIN
    speed = wind_speed(fields[U].astype(np.float64), fields[V].astype(np.float64))
    rh = fields[RH].astype(np.float64)
    frost = hazard(t_c, considered & (t_c < thresholds.frost_c), considered, grid, worst_is_min=True)
    wind = hazard(speed, considered & (speed > thresholds.wind_ms), considered, grid, worst_is_min=False)
    dry = hazard(rh, considered & (rh < thresholds.dry_rh), considered, grid, worst_is_min=True)
    level = alert_level([frost.area_pct, wind.area_pct, dry.area_pct])
    return HourAlerts(level=level, frost=frost, strong_wind=wind, dry_air=dry)


def highest_level(levels: list[str]) -> str:
    """Return the most severe of several alert levels.

    Args:
        levels: Levels among ``none``, ``low``, ``moderate`` and ``high``.

    Returns:
        The most severe level (``none`` for an empty list).
    """
    order = ("none", "low", "moderate", "high")
    return max(levels, key=order.index, default="none")


@dataclass(frozen=True)
class FrostCalibration:
    """Width of the Gaussian error put around the predicted temperature to turn it into a frost probability.

    Read from ``<bundle_dir>/frost_sigma.json``, written by ``analysis/presentation/prob_01_fit_eval.py``: one sigma
    for every hour and pixel, fitted on the near validation cut and checked on the far cut.

    Attributes:
        sigma_k: Standard deviation of the temperature error, in K (the same in °C).
        thresholds_c: Thresholds (°C) the sigma was fitted and checked on.
        fitted_on: Validation cut the sigma was fitted on.
        checked_on: Validation cut it was checked on.
        source: Script and log that produced the file.
    """

    sigma_k: float
    thresholds_c: tuple[float, ...]
    fitted_on: str
    checked_on: str
    source: str

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> FrostCalibration:
        """Build the calibration from the content of ``frost_sigma.json``.

        Args:
            values: The decoded file (method, layout, sigma_k, thresholds_c, fitted_on, checked_on, source).

        Returns:
            The calibration.

        Raises:
            ValueError: If the method is not the single-sigma Gaussian or sigma is not a positive finite number.
        """
        if values["method"] != FROST_METHOD or values["layout"] != FROST_LAYOUT:
            raise ValueError(f"Only the {FROST_LAYOUT!r} {FROST_METHOD!r} frost calibration is supported, got "
                             f"{values['layout']!r} {values['method']!r}")
        sigma = float(values["sigma_k"]["all"])
        if not (math.isfinite(sigma) and sigma > 0.0):
            raise ValueError(f"sigma_k must be a positive number, got {sigma}")
        return cls(sigma_k=sigma, thresholds_c=tuple(float(t) for t in values["thresholds_c"]),
                   fitted_on=str(values["fitted_on"]), checked_on=str(values["checked_on"]),
                   source=str(values["source"]))

    @classmethod
    def load(cls, path: Path) -> FrostCalibration:
        """Read the calibration file.

        Args:
            path: Location of ``frost_sigma.json``.

        Returns:
            The calibration.
        """
        return cls.from_dict(json.loads(path.read_text()))

    def method(self) -> str:
        """Describe how the probability is computed, for the response body.

        Returns:
            The formula with its numbers.
        """
        fitted = " and ".join(f"{t:g} °C" for t in self.thresholds_c)
        return (f"p = Phi((threshold_c - T_c) / sigma_k): T_c is the v10b temperature of the pixel in °C, Phi the "
                f"standard normal CDF and sigma_k = {self.sigma_k:g} K, one value for every hour and pixel, fitted on "
                f"the {self.fitted_on} validation cut and checked on the {self.checked_on} cut at {fitted}; other "
                f"thresholds reuse the same sigma. A pixel counts as frost when p >= {FROST_DECISION_P:g}, i.e. when "
                f"T_c <= threshold_c.")


@dataclass(frozen=True)
class FrostHour:
    """Frost probability over the domain for one valid time.

    Attributes:
        pixels: Number of pixels with ``p >= FROST_DECISION_P``.
        area_pct: ``pixels`` as a percentage of the 2450 pixels.
        expected_area_pct: Mean probability over the pixels, in percent: the expected frozen share of the domain.
        max_p: Highest probability of the hour.
        max_pixel: The pixel with ``max_p`` (the coldest one).
        max_pixel_t_c: Predicted temperature of ``max_pixel``, in °C.
    """

    pixels: int
    area_pct: float
    expected_area_pct: float
    max_p: float
    max_pixel: Pixel
    max_pixel_t_c: float


def frost_probability(t_k: np.ndarray, threshold_c: float, sigma_k: float) -> np.ndarray:
    """Probability that the true temperature is below a threshold, given the predicted one.

    ``p = Phi((threshold_c - T_c) / sigma_k)`` with ``Phi`` the standard normal CDF, written as
    ``erfc(-z / sqrt(2)) / 2``.

    Args:
        t_k: Predicted temperature in kelvin, any shape.
        threshold_c: Frost threshold in °C.
        sigma_k: Standard deviation of the temperature error, in K.

    Returns:
        Probabilities in [0, 1], float64, the shape of ``t_k``.
    """
    z = (threshold_c - (np.asarray(t_k, dtype=np.float64) - KELVIN)) / sigma_k
    return (0.5 * _ERFC(-z / math.sqrt(2.0))).astype(np.float64)


def hour_frost(probability: np.ndarray, t_c: np.ndarray, grid: StaticGrid) -> FrostHour:
    """Summarise the frost probability map of one valid time.

    Args:
        probability: Frost probability of every pixel, shape (70, 35).
        t_c: Predicted temperature in °C, shape (70, 35).
        grid: The static grid.

    Returns:
        Frost share of the domain, expected frozen share and the pixel with the highest probability. That pixel is
        found as the coldest one: p falls with T, and far below the threshold p rounds to exactly 1 for many pixels.
    """
    count = int((probability >= FROST_DECISION_P).sum())
    row, col = np.unravel_index(int(t_c.argmin()), t_c.shape)
    return FrostHour(pixels=count, area_pct=100.0 * count / probability.size,
                     expected_area_pct=100.0 * float(probability.mean()), max_p=float(probability[row, col]),
                     max_pixel=pixel_at(grid, int(row), int(col)), max_pixel_t_c=float(t_c[row, col]))
