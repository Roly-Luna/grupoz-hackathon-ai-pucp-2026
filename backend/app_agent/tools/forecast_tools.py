"""Agent tools that read a stored forecast of the model API and condense it for the LLM.

All times are returned in Lima local time (UTC-5) as ``YYYY-MM-DD HH:MM``. Temperatures are in °C.
"""

from typing import Any

from langchain.tools import ToolRuntime

from app.tools.catalog_tools import activity_catalog, resolve_activity
from app.tools.model_api import (
    ALERT_DRY_RH_RANGE,
    ALERT_FROST_RANGE,
    ALERT_WIND_RANGE,
    FROST_THRESHOLD_RANGE,
    MAX_ELEVATION_M,
    MIN_ELEVATION_M,
    ToolError,
    check_point,
    check_range,
    compass,
    k_to_c,
    location,
    model_get,
    resolve_forecast_id,
    to_local,
)
from app.tools.places import nearest_place

LEVELS = {"none": "ninguno", "low": "bajo", "moderate": "moderado", "high": "alto"}
STATUS = {"good": "bueno", "fair": "aceptable", "poor": "no apto"}
QUALITY = {"good": "ideal", "fair": "tolerada"}
TIME_NOTE = "Horas locales de Lima (UTC-5). El modelo pronostica cada 3 horas."
NEAR_KM = 15.0  # name the closest known place only when it is really close


def _r(value: float, digits: int = 1) -> float:
    """Rounds and turns -0.0 into 0.0."""
    return round(value, digits) + 0.0


def _near(lat: float, lon: float) -> dict[str, Any]:
    """Names the closest known place: ``{"near": place}`` within NEAR_KM, else ``{"reference": "a 39 km al oeste de X"}``.

    The reference lets the LLM describe a remote pixel without inventing a town name.
    """
    near = nearest_place(lat, lon)
    if near["distance_km"] <= NEAR_KM:
        return {"near": {"name": near["name"], "distance_km": near["distance_km"]}}
    return {"reference": f"a {near['distance_km']:.0f} km {near['direction']} de {near['name']}"}


def _spot(raw: dict[str, Any], value_key: str = "value") -> dict[str, Any]:
    """Condenses a pixel of the API (lat, lon, elevation, value) and names the closest known place."""
    return {
        "value": raw[value_key],
        "lat": raw["lat"],
        "lon": raw["lon"],
        "elevation_m": raw["elevation_m"],
        **_near(raw["lat"], raw["lon"]),
    }


def get_forecast_overview(forecast_id: str, runtime: ToolRuntime = None) -> dict[str, Any]:
    """Summarises the whole 3 km forecast of the domain, hour by hour.

    Use it for a general picture of the day: how cold or warm it gets over the Cordillera Blanca,
    how humid, the strongest wind and how much of the area is below 0 °C (frost).

    Args:
        forecast_id: UUID of the forecast on screen (forecast_id of the screen context; never invent one).
        runtime: Filled in by the agent framework; do not pass it.

    Returns:
        Per forecast hour (local time): T min/mean/max °C, RH min/max %, max wind m/s and % of the
        area below 0 °C; plus the coldest hour, the coldest pixel and the hours with frost somewhere.
    """
    try:
        forecast_id = resolve_forecast_id(forecast_id, runtime)
        # cells=0:0 returns the per-hour domain summary without the 70x35 grid.
        forecast = model_get(f"/v1/forecasts/{forecast_id}", {"cells": "0:0"})
        # wind_ms=0 makes the "strong wind" worst pixel the windiest pixel of each hour.
        alerts = model_get(f"/v1/forecasts/{forecast_id}/alerts", {"frost_c": 0, "wind_ms": 0, "dry_rh": 20})
    except ToolError as error:
        return {"error": str(error)}

    alerts_by_time = {item["valid_time"]: item for item in alerts["times"]}
    hours = []
    coldest_pixel = None
    for item in forecast["forecasts"]:
        summary = item["summary"]
        alert = alerts_by_time.get(item["valid_time"], {})
        windiest = (alert.get("strong_wind") or {}).get("worst")
        frost = alert.get("frost") or {}
        hours.append(
            {
                "local": to_local(item["valid_time"]),
                "t_min_c": k_to_c(summary["t"]["min"]),
                "t_mean_c": k_to_c(summary["t"]["mean"]),
                "t_max_c": k_to_c(summary["t"]["max"]),
                "rh_min": round(summary["rh"]["min"]),
                "rh_max": round(summary["rh"]["max"]),
                "wind_max_ms": round(windiest["value"], 1) if windiest else 0.0,
                "frost_area_pct": frost.get("area_pct", 0.0),
            }
        )
        worst = frost.get("worst")
        if worst and (coldest_pixel is None or worst["value"] < coldest_pixel["value"]):
            coldest_pixel = {**_spot(worst), "local": to_local(item["valid_time"])}

    coldest = min(hours, key=lambda hour: hour["t_min_c"])
    warmest = max(hours, key=lambda hour: hour["t_max_c"])
    windiest_hour = max(hours, key=lambda hour: hour["wind_max_ms"])
    result: dict[str, Any] = {
        "forecast_id": forecast_id,
        "period_local": f"{hours[0]['local']} a {hours[-1]['local']}",
        "pixels": 2450,
        "hours": hours,
        "coldest_hour": {"local": coldest["local"], "t_min_c": coldest["t_min_c"]},
        "warmest_hour": {"local": warmest["local"], "t_max_c": warmest["t_max_c"]},
        "windiest_hour": {"local": windiest_hour["local"], "wind_max_ms": windiest_hour["wind_max_ms"]},
        "frost_hours": [hour["local"] for hour in hours if hour["frost_area_pct"] > 0],
        "note": TIME_NOTE,
    }
    if coldest_pixel:
        coldest_pixel["value_c"] = coldest_pixel.pop("value")
        result["coldest_pixel"] = coldest_pixel
    if forecast.get("mode") == "fast":
        result["mode"] = "rápido (8 U-Nets)"
    return result


def get_point_forecast(forecast_id: str, lat: float, lon: float, runtime: ToolRuntime = None) -> dict[str, Any]:
    """Gets the hourly forecast at one site: the nearest 3 km pixel to lat/lon.

    Use it for questions about a specific place or field (temperature, humidity, wind, frost hours).
    Resolve a named place with find_place first, or use the lat/lon of the screen context.

    Args:
        forecast_id: UUID of the forecast on screen (forecast_id of the screen context; never invent one).
        lat: Latitude in decimal degrees, between -10.2776 and -8.3897.
        lon: Longitude in decimal degrees, between -78.0466 and -77.09.
        runtime: Filled in by the agent framework; do not pass it.

    Returns:
        The pixel elevation and, per hour (local time): T °C, RH %, dew point °C, wind speed m/s and
        the direction it blows from; plus T min/max and the frost hours (T < 0 °C) and frost-risk hours
        (0 <= T < 2 °C).
    """
    try:
        forecast_id = resolve_forecast_id(forecast_id, runtime)
        lat, lon = check_point(lat, lon)
        data = model_get(f"/v1/forecasts/{forecast_id}/point", {"lat": lat, "lon": lon})
    except ToolError as error:
        return {"error": str(error)}

    hours = [
        {
            "local": to_local(item["valid_time"]),
            "t_c": _r(item["t_c"]),
            "rh": round(item["rh"]),
            "dew_point_c": _r(item["dew_point_c"]),
            "wind_ms": round(item["wind_speed_ms"], 1),
            "wind_from": compass(item["wind_direction_deg"], item["wind_speed_ms"]),
        }
        for item in data["series"]
    ]
    coldest = min(hours, key=lambda hour: hour["t_c"])
    warmest = max(hours, key=lambda hour: hour["t_c"])
    return {
        "location": {**location(data["location"]), **_near(lat, lon)},
        "hours": hours,
        "t_min": {"t_c": coldest["t_c"], "local": coldest["local"]},
        "t_max": {"t_c": warmest["t_c"], "local": warmest["local"]},
        "frost_hours": [hour["local"] for hour in hours if hour["t_c"] < 0],
        "frost_risk_hours": [hour["local"] for hour in hours if 0 <= hour["t_c"] < 2],
        "note": TIME_NOTE,
    }


def get_frost_risk(
    forecast_id: str,
    threshold_c: float = 0.0,
    lat: float | None = None,
    lon: float | None = None,
    runtime: ToolRuntime = None,
) -> dict[str, Any]:
    """Gets the calibrated frost probability per hour, for the whole domain and optionally a site.

    Use it for "¿habrá helada?" questions. The probability is p = Phi((threshold_c - T) / 0.8 K):
    p >= 0.5 means T <= threshold_c. Give lat and lon together to also get the site's probability.

    Args:
        forecast_id: UUID of the forecast on screen (forecast_id of the screen context; never invent one).
        threshold_c: Frost threshold in °C, from -5 to 5 (0 = helada; 2 = riesgo de helada).
        lat: Optional site latitude, between -10.2776 and -8.3897.
        lon: Optional site longitude, between -78.0466 and -77.09.
        runtime: Filled in by the agent framework; do not pass it.

    Returns:
        Per hour (local time): % of the domain at or below the threshold, the expected % (sum of
        probabilities), the coldest pixel's T and, if a site was given, its T and probability p; plus
        the peak hour, the coldest pixel with the closest known place and the site's frost hours.
    """
    try:
        forecast_id = resolve_forecast_id(forecast_id, runtime)
        threshold_c = check_range("threshold_c", threshold_c, FROST_THRESHOLD_RANGE, "°C")
        if (lat is None) != (lon is None):
            raise ToolError("Para la probabilidad en un sitio hay que dar lat y lon juntos (o ninguno, para todo el dominio).")
        if lat is not None:
            lat, lon = check_point(lat, lon)
        data = model_get(f"/v1/forecasts/{forecast_id}/frost", {"threshold_c": threshold_c, "lat": lat, "lon": lon})
    except ToolError as error:
        return {"error": str(error)}

    hours = []
    coldest_pixel = None
    for item in data["times"]:
        local = to_local(item["valid_time"])
        hour = {
            "local": local,
            "area_pct": item["area_pct"],
            "expected_area_pct": item["expected_area_pct"],
            "coldest_t_c": _r(item["max_pixel"]["t_c"]),
        }
        if "point" in item and item["point"]:
            hour["site_t_c"] = _r(item["point"]["t_c"])
            hour["site_p"] = item["point"]["p"]
        hours.append(hour)
        if coldest_pixel is None or item["max_pixel"]["t_c"] < coldest_pixel["value"]:
            coldest_pixel = {**_spot(item["max_pixel"], "t_c"), "local": local}

    peak = max(hours, key=lambda hour: hour["area_pct"])
    coldest_pixel["t_c"] = _r(coldest_pixel.pop("value"))
    result: dict[str, Any] = {
        "threshold_c": threshold_c,
        "method": "p = Phi((umbral - T) / 0.8 K), calibrada; helada si p >= 0.5",
        "hours": hours,
        "peak": {"local": peak["local"], "area_pct": peak["area_pct"]},
        "domain_frost_hours": [hour["local"] for hour in hours if hour["area_pct"] > 0],
        "coldest_pixel": coldest_pixel,
        "note": TIME_NOTE,
    }
    if data.get("location"):
        site_hours = [hour for hour in hours if "site_p" in hour]
        top = max(site_hours, key=lambda hour: hour["site_p"])
        coldest = min(site_hours, key=lambda hour: hour["site_t_c"])
        site: dict[str, Any] = {
            **location(data["location"]),
            **_near(lat, lon),
            "t_min_c": coldest["site_t_c"],
            "t_min_local": coldest["local"],
            "max_p": top["site_p"],
            "frost_hours": [hour["local"] for hour in site_hours if hour["site_p"] >= 0.5],
        }
        if top["site_p"] > 0:
            site["max_p_local"] = top["local"]
        result["site"] = site
    return result


def get_area_alerts(
    forecast_id: str,
    frost_c: float = 0.0,
    wind_ms: float = 12.0,
    dry_rh: float = 20.0,
    max_elevation_m: float | None = None,
    runtime: ToolRuntime = None,
) -> dict[str, Any]:
    """Finds where and when there is frost, strong wind or very dry air over the domain.

    Use it for "¿dónde hay viento fuerte?", "¿dónde está más seco?" or area-wide hazard questions.
    Set max_elevation_m (e.g. 4000) to count only inhabited/farmed pixels at or below that height.

    Args:
        forecast_id: UUID of the forecast on screen (forecast_id of the screen context; never invent one).
        frost_c: Frost when T < frost_c, in °C, from -30 to 15. Default 0.
        wind_ms: Strong wind when speed > wind_ms, in m/s, from 0 to 60. Default 12.
        dry_rh: Very dry air when RH < dry_rh, in %, from 0 to 100. Default 20.
        max_elevation_m: Optional; only pixels at or below this elevation in metres (115.3 to 5781.8).
        runtime: Filled in by the agent framework; do not pass it.

    Returns:
        Per hour (local time): alert level and % of the area for each hazard; the hours with each
        alert; and the worst pixel of each hazard with its value, elevation and closest known place.
    """
    try:
        forecast_id = resolve_forecast_id(forecast_id, runtime)
        frost_c = check_range("frost_c", frost_c, ALERT_FROST_RANGE, "°C")
        wind_ms = check_range("wind_ms", wind_ms, ALERT_WIND_RANGE, "m/s")
        dry_rh = check_range("dry_rh", dry_rh, ALERT_DRY_RH_RANGE, "%")
        if max_elevation_m is not None:
            max_elevation_m = check_range("max_elevation_m", max_elevation_m, (MIN_ELEVATION_M, MAX_ELEVATION_M), "m")
        data = model_get(
            f"/v1/forecasts/{forecast_id}/alerts",
            {"frost_c": frost_c, "wind_ms": wind_ms, "dry_rh": dry_rh, "max_elevation_m": max_elevation_m},
        )
    except ToolError as error:
        return {"error": str(error)}

    hazards = {"frost": min, "strong_wind": max, "dry_air": min}
    hours = []
    alert_hours: dict[str, list[str]] = {name: [] for name in hazards}
    worst: dict[str, dict[str, Any]] = {}
    for item in data["times"]:
        local = to_local(item["valid_time"])
        hour = {"local": local, "level": LEVELS.get(item["level"], item["level"])}
        for name, pick in hazards.items():
            hazard = item[name]
            hour[f"{name}_pct"] = hazard["area_pct"]
            if hazard["pixels"]:
                alert_hours[name].append(local)
            spot = hazard.get("worst")
            if spot and (name not in worst or pick(spot["value"], worst[name]["value"]) == spot["value"]):
                worst[name] = {**_spot(spot), "unit": spot["unit"], "local": local}
        hours.append(hour)

    return {
        "thresholds": {"frost_c": frost_c, "wind_ms": wind_ms, "dry_rh": dry_rh, "max_elevation_m": max_elevation_m},
        "pixels_considered": data["pixels_considered"],
        "overall_level": LEVELS.get(data["overall_level"], data["overall_level"]),
        "levels": "ninguno = 0 píxeles; bajo < 10 %; moderado 10-30 %; alto >= 30 % del área",
        "hours": hours,
        "alert_hours": alert_hours,
        "worst": worst,
        "note": TIME_NOTE,
    }


def get_activity_recommendation(
    forecast_id: str, lat: float, lon: float, activity: str, runtime: ToolRuntime = None
) -> dict[str, Any]:
    """Recommends the best hours for a field activity at a site, from the 3 km forecast.

    Use it for "¿cuándo puedo fumigar / secar / volar el dron / subir / vaciar concreto?" and for
    frost protection ("¿hasta qué hora tengo para proteger mis cultivos?"). Resolve the place with
    find_place or use the lat/lon of the screen context.

    Args:
        forecast_id: UUID of the forecast on screen (forecast_id of the screen context; never invent one).
        lat: Latitude in decimal degrees, between -10.2776 and -8.3897.
        lon: Longitude in decimal degrees, between -78.0466 and -77.09.
        activity: One of spraying, frost_protection, mountaineering, drone_flight, crop_drying,
            outdoor_works (Spanish words such as "fumigar", "heladas", "trekking", "dron", "secado"
            or "obras" are also accepted).
        runtime: Filled in by the agent framework; do not pass it.

    Returns:
        The site's summary sentence, the deadline to act (frost protection), the best windows
        (ideal / tolerada) in local time, and per hour its status, conditions and the limiting rules.
    """
    try:
        forecast_id = resolve_forecast_id(forecast_id, runtime)
        lat, lon = check_point(lat, lon)
        activity_id = resolve_activity(activity)
        data = model_get(
            f"/v1/forecasts/{forecast_id}/recommendations", {"lat": lat, "lon": lon, "activity": activity_id}
        )
    except ToolError as error:
        return {"error": str(error)}

    try:
        needs = next(item["looks_for"] for item in activity_catalog() if item["id"] == activity_id)
    except (ToolError, StopIteration):
        needs = None
    windows = [
        {
            "from": to_local(window["start_local"]),
            "to": to_local(window["end_local"]),
            "quality": QUALITY.get(window["quality"], window["quality"]),
            "slots": window["slots"],
            "score": window["score"],
        }
        for window in data["best_windows"][:3]
    ]
    hours = []
    for item in data["times"]:
        conditions = item["conditions"]
        hour = {
            "local": to_local(item["local_time"]),
            "status": STATUS.get(item["status"], item["status"]),
            "score": item["score"],
            "t_c": _r(conditions["t_c"]),
            "rh": round(conditions["rh"]),
            "wind_ms": round(conditions["wind_speed_ms"], 1),
        }
        if activity_id == "mountaineering":
            hour["wind_chill_c"] = _r(conditions["wind_chill_c"])
        limits = [reason for reason in item["reasons"] if not reason.endswith("✓")]
        if limits:
            hour["limits"] = limits
        hours.append(hour)

    result: dict[str, Any] = {
        "activity": data["activity"],
        "location": {**location(data["location"]), **_near(lat, lon)},
        "summary": data["summary"],
        "best_windows": windows,
        "hours": hours,
        "note": (
            f"{TIME_NOTE} Una ventana va del primer al último horario apto, ambos incluidos. "
            "En limits: ✗ = fuera de lo tolerado, ~ = tolerado pero no ideal."
        ),
    }
    if needs:
        result["needs"] = needs
    if data.get("act_before_local"):
        result["act_before_local"] = to_local(data["act_before_local"])
    return result
