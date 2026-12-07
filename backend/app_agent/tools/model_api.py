"""HTTP client and shared helpers for the agent tools that call the model API (app_modelo).

Every tool returns compact JSON for the LLM. On failure it returns ``{"error": "..."}``
with a Spanish hint the agent can relay to the user.
"""

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from langchain.tools import ToolRuntime

from app.settings import get_settings

# Accepted query bounds of the model API (live OpenAPI spec of app_modelo).
LAT_RANGE = (-10.2776, -8.3897)
LON_RANGE = (-78.0466, -77.09)
FROST_THRESHOLD_RANGE = (-5.0, 5.0)  # /frost threshold_c
ALERT_FROST_RANGE = (-30.0, 15.0)  # /alerts frost_c
ALERT_WIND_RANGE = (0.0, 60.0)  # /alerts wind_ms
ALERT_DRY_RH_RANGE = (0.0, 100.0)  # /alerts dry_rh
MIN_ELEVATION_M = 115.3  # /alerts max_elevation_m lower bound (lowest pixel)
MAX_ELEVATION_M = 5781.8  # highest pixel of the grid

# Prefix of the screen-context message that app.agent.core puts before each user message (kept in sync by hand:
# importing it from core would be circular).
CONTEXT_PREFIX = "[Contexto de la pantalla]"

LIMA = timezone(timedelta(hours=-5), "America/Lima")
GET_TIMEOUT = httpx.Timeout(90.0, connect=5.0)

NO_FORECAST_HINT = (
    "No hay un pronóstico activo. Pide al usuario que elija una fecha y presione «Predecir» "
    "para generar el pronóstico a 3 km."
)

_COMPASS = (
    "del norte",
    "del nor-noreste",
    "del noreste",
    "del este-noreste",
    "del este",
    "del este-sureste",
    "del sureste",
    "del sur-sureste",
    "del sur",
    "del sur-suroeste",
    "del suroeste",
    "del oeste-suroeste",
    "del oeste",
    "del oeste-noroeste",
    "del noroeste",
    "del nor-noroeste",
)


class ToolError(Exception):
    """A failure the tool reports to the LLM as ``{"error": message}``."""


def model_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sends a GET to the model API and returns the JSON body.

    Args:
        path: Path under the model API, e.g. ``/v1/activities``.
        params: Query parameters; ``None`` values are dropped.

    Returns:
        The decoded JSON body.

    Raises:
        ToolError: The API rejected the request or could not be reached. The message is in Spanish.
    """
    settings = get_settings()
    query = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        response = httpx.get(f"{settings.model_api_url}{path}", params=query, timeout=GET_TIMEOUT)
    except httpx.TimeoutException as error:
        raise ToolError("El servicio del modelo tardó demasiado en responder; intenta de nuevo en unos segundos.") from error
    except httpx.HTTPError as error:
        raise ToolError("El servicio del modelo no está disponible en este momento; intenta de nuevo más tarde.") from error
    if response.status_code == 404:
        raise ToolError(f"El pronóstico no existe o ya fue borrado. {NO_FORECAST_HINT}")
    if response.status_code == 422:
        raise ToolError(f"El servicio del modelo rechazó los parámetros: {'; '.join(_api_errors(response))}")
    if response.status_code == 503:
        raise ToolError(f"El servicio del modelo no está listo ({_api_message(response)}); intenta de nuevo más tarde.")
    if response.is_error:
        raise ToolError(f"El servicio del modelo respondió con error {response.status_code}: {_api_message(response)}")
    return response.json()


def _api_message(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.text[:200]
    if isinstance(detail, dict):
        return str(detail.get("message", ""))[:200]
    return str(detail)[:200]


def _api_errors(response: httpx.Response) -> list[str]:
    try:
        detail = response.json().get("detail")
    except ValueError:
        return [response.text[:200]]
    if isinstance(detail, dict):
        return [str(item) for item in detail.get("errors") or [detail.get("message", "")]][:5]
    return [str(detail)[:200]]


def check_forecast_id(forecast_id: str | None) -> str:
    """Validates a forecast id (UUID).

    Args:
        forecast_id: The id given by the LLM.

    Returns:
        The normalised id.

    Raises:
        ToolError: The id is missing or is not a UUID.
    """
    if not forecast_id or not str(forecast_id).strip():
        raise ToolError(NO_FORECAST_HINT)
    try:
        return str(uuid.UUID(str(forecast_id).strip()))
    except ValueError as error:
        raise ToolError(
            f"'{forecast_id}' no es un forecast_id válido (debe ser un UUID, el del pronóstico en pantalla). "
            f"{NO_FORECAST_HINT}"
        ) from error


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if isinstance(content, list):
        content = "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return content if isinstance(content, str) else ""


def screen_forecast_ids(state: Any) -> list[str | None]:
    """Reads the forecast ids of the screen-context messages of a thread, oldest first.

    Args:
        state: Graph state of the agent (a dict with ``messages``).

    Returns:
        One entry per screen-context message: its forecast_id, or None when it had none.
    """
    messages = state.get("messages", []) if isinstance(state, dict) else getattr(state, "messages", [])
    ids: list[str | None] = []
    for message in messages:
        text = _message_text(message)
        if not text.startswith(CONTEXT_PREFIX) or "{" not in text:
            continue
        try:
            context = json.loads(text[text.index("{") :])
        except ValueError:
            continue
        raw = context.get("forecast_id") if isinstance(context, dict) else None
        try:
            ids.append(str(uuid.UUID(str(raw))) if raw else None)
        except ValueError:
            ids.append(None)
    return ids


def resolve_forecast_id(forecast_id: str | None, runtime: ToolRuntime | None) -> str:
    """Picks the forecast a tool must read, guarding against ids the LLM made up.

    Inside the agent the screen context is the source of truth: an id the LLM passes is used only if it
    appeared in a screen context of the thread; otherwise the latest on-screen forecast is used. Called
    directly (no runtime), the given id is only validated.

    Args:
        forecast_id: The id given by the LLM.
        runtime: Tool runtime injected by the agent, or None outside the agent.

    Returns:
        The forecast id (UUID).

    Raises:
        ToolError: There is no forecast to read (the user has not pressed «Predecir») or the id is invalid.
    """
    if runtime is None:
        return check_forecast_id(forecast_id)
    known = screen_forecast_ids(runtime.state)
    try:
        given = check_forecast_id(forecast_id)
    except ToolError:
        given = None
    if given and given in known:
        return given
    latest = known[-1] if known else None
    if latest:
        return latest
    raise ToolError(NO_FORECAST_HINT)


def check_point(lat: float, lon: float) -> tuple[float, float]:
    """Validates that a coordinate lies inside the model domain.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.

    Returns:
        The coordinate as floats.

    Raises:
        ToolError: The coordinate is missing or outside the domain.
    """
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as error:
        raise ToolError("lat y lon deben ser números en grados decimales (p. ej. lat -9.527, lon -77.528).") from error
    if not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]):
        raise ToolError(
            f"El punto ({lat}, {lon}) está fuera del dominio del modelo (Cordillera Blanca y Callejón de Huaylas): "
            f"lat entre {LAT_RANGE[0]} y {LAT_RANGE[1]}, lon entre {LON_RANGE[0]} y {LON_RANGE[1]}. "
            "Usa find_place con el nombre de un lugar del dominio."
        )
    return lat, lon


def check_range(name: str, value: float, bounds: tuple[float, float], unit: str) -> float:
    """Validates a numeric threshold against the API bounds.

    Args:
        name: Parameter name, for the message.
        value: Value given by the LLM.
        bounds: Inclusive (min, max).
        unit: Unit, for the message.

    Returns:
        The value as float.

    Raises:
        ToolError: The value is not a number or is out of bounds.
    """
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ToolError(f"{name} debe ser un número ({unit}).") from error
    if not bounds[0] <= value <= bounds[1]:
        raise ToolError(f"{name} = {value} {unit} está fuera del rango permitido ({bounds[0]} a {bounds[1]} {unit}).")
    return value


def to_local(valid_time: str) -> str:
    """Converts an ISO UTC time of the API to Lima local time.

    Args:
        valid_time: ISO 8601 time, e.g. ``2024-07-10T09:00:00Z`` or with an offset.

    Returns:
        Local time as ``YYYY-MM-DD HH:MM`` (America/Lima, UTC-5).
    """
    moment = datetime.fromisoformat(valid_time.replace("Z", "+00:00"))
    return moment.astimezone(LIMA).strftime("%Y-%m-%d %H:%M")


def compass(direction_deg: float | None, speed_ms: float | None = None) -> str:
    """Names the direction the wind blows from, in Spanish.

    Args:
        direction_deg: Meteorological direction (where the wind comes from), degrees clockwise from north.
        speed_ms: Wind speed; under 0.5 m/s the wind is reported as calm.

    Returns:
        A phrase such as ``"del este"`` or ``"calma"``.
    """
    if direction_deg is None or (speed_ms is not None and speed_ms < 0.5):
        return "calma"
    return _COMPASS[round((direction_deg % 360) / 22.5) % 16]


def k_to_c(kelvin: float) -> float:
    """Converts Kelvin to degrees Celsius, rounded to 0.1.

    Args:
        kelvin: Temperature in K.

    Returns:
        Temperature in °C.
    """
    return round(kelvin - 273.15, 1) + 0.0


def location(raw: dict[str, Any]) -> dict[str, Any]:
    """Condenses the ``location`` block of the point-like endpoints.

    Args:
        raw: ``location`` from the API (requested and pixel coordinates).

    Returns:
        The pixel centre, its elevation and the distance to the requested point.
    """
    return {
        "pixel_lat": raw["lat"],
        "pixel_lon": raw["lon"],
        "pixel_elevation_m": raw["elevation_m"],
        "distance_km": raw["distance_km"],
    }
