"""Agent tools that describe what the system can do: the activity catalog and the model card."""

import unicodedata
from typing import Any

from app.tools.model_api import LAT_RANGE, LON_RANGE, ToolError, model_get

ACTIVITY_IDS = ("spraying", "frost_protection", "mountaineering", "drone_flight", "crop_drying", "outdoor_works")

# Spanish words the user (or the LLM) may use for each activity, accent-free and lower-case.
ACTIVITY_ALIASES = {
    "spraying": ("fumigar", "fumigacion", "fumigación", "agroquimicos", "pulverizar", "aplicar", "plaguicida"),
    "frost_protection": ("helada", "heladas", "proteccion", "protección contra heladas", "proteger", "ganado"),
    "mountaineering": ("trekking", "montanismo", "andinismo", "ascenso", "escalar", "caminata", "subir", "turismo"),
    "drone_flight": ("dron", "drone", "drones", "vuelo", "volar"),
    "crop_drying": ("secado", "secar", "cosecha", "granos", "chuno", "chuño", "quinua", "maiz"),
    "outdoor_works": ("obras", "obra", "concreto", "construccion", "vaciado", "fraguado"),
}

_catalog_cache: list[dict[str, Any]] = []


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower().strip())
    return "".join(char for char in decomposed if not unicodedata.combining(char)).replace("-", "_").replace(" ", "_")


def resolve_activity(activity: str) -> str:
    """Maps an activity id or a Spanish word to an activity id of the API.

    Args:
        activity: Id (e.g. ``spraying``) or a Spanish word (e.g. ``fumigar``).

    Returns:
        The activity id.

    Raises:
        ToolError: The activity is unknown.
    """
    key = _plain(activity or "")
    if key in ACTIVITY_IDS:
        return key
    if len(key) >= 3:
        for activity_id, aliases in ACTIVITY_ALIASES.items():
            if any(_plain(alias) in key or key in _plain(alias) for alias in aliases):
                return activity_id
    raise ToolError(
        f"Actividad desconocida '{activity}'. Usa una de: spraying (fumigar), frost_protection (protección contra "
        "heladas), mountaineering (trekking), drone_flight (dron), crop_drying (secado), outdoor_works (obras)."
    )


def activity_catalog() -> list[dict[str, Any]]:
    """Returns the activity catalog of the model API, cached after the first success.

    Returns:
        The ``activities`` list of ``GET /v1/activities``.

    Raises:
        ToolError: The model API could not be reached.
    """
    if not _catalog_cache:
        _catalog_cache.extend(model_get("/v1/activities")["activities"])
    return _catalog_cache


def _bounds(low: float | None, high: float | None, unit: str) -> str:
    """Formats an inclusive range with open sides, e.g. '1-4 m/s', '>= 10 °C'."""
    if low is not None and high is not None:
        return f"{low:g}-{high:g} {unit}"
    if low is not None:
        return f">= {low:g} {unit}"
    if high is not None:
        return f"<= {high:g} {unit}"
    return "sin límite"


def list_activities() -> dict[str, Any]:
    """Lists the field activities the assistant can recommend hours for, and what each one needs.

    Use it when the user asks what the assistant can do, which activities exist, or why an hour is
    good or bad for an activity (the rule limits).

    Returns:
        Per activity: id, Spanish name, who it is for, the conditions it looks for and its rules
        (ideal and tolerated ranges).
    """
    try:
        catalog = activity_catalog()
    except ToolError as error:
        return {"error": str(error)}
    activities = []
    for item in catalog:
        rules = [
            f"{rule['label']}: ideal {_bounds(rule['ideal_min'], rule['ideal_max'], rule['unit'])}, "
            f"tolerado {_bounds(rule['tolerated_min'], rule['tolerated_max'], rule['unit'])}"
            for rule in item["rules"]
        ]
        activities.append(
            {
                "id": item["id"],
                "name": item["name"],
                "for_whom": item["for_whom"],
                "needs": item["looks_for"],
                "rules": rules,
            }
        )
    return {
        "activities": activities,
        "method": (
            "Reglas heurísticas transparentes sobre el pronóstico a 3 km del píxel más cercano: una hora es "
            "buena si todas las reglas están en su rango ideal, aceptable si todas están al menos en el tolerado."
        ),
        "also_available": [
            "probabilidad de helada por hora (dominio o sitio)",
            "alertas por área: helada, viento fuerte, aire seco",
            "serie horaria en un punto: temperatura, humedad, viento",
            "resumen del día en toda la Cordillera Blanca",
        ],
    }


def get_model_info() -> dict[str, Any]:
    """Describes the downscaling model behind the forecasts: what it does, resolution, variables, speed.

    Use it when the user asks how the forecast is made, why 3 km matters, or how it compares with
    the free global forecast (GFS, about 27 km) or a WRF run.

    Returns:
        A short description: input and output resolution, variables, forecast hours in local time,
        domain, run modes and typical latency.
    """
    try:
        card = model_get("/v1/model")
    except ToolError as error:
        return {"error": str(error)}
    output_grid = card["output"]["grid"]
    input_grid = card["input"]["grid"]
    modes = {mode["name"]: mode["unet_count"] for mode in card.get("modes", [])}
    low, high = card["output"]["elevation_range_m"]
    local_hours = sorted((hour - 5) % 24 for hour in card["input"]["target_hours_utc"])
    return {
        "name": f"{card['name']} {card['version']}",
        "what": (
            "Convierte el pronóstico global gratuito GFS (un valor cada ~27 km) en mapas de unos 3 km sobre la "
            "Cordillera Blanca y el Callejón de Huaylas, con un ensamble de redes neuronales (U-Nets) y modelos "
            "estadísticos entrenados para imitar al modelo regional WRF."
        ),
        "input": f"GFS horario, malla {input_grid['rows']}x{input_grid['cols']} de 0.25° (~27 km)",
        "output": f"malla {output_grid['rows']}x{output_grid['cols']} = {output_grid['rows'] * output_grid['cols']} píxeles de ~3 km",
        "variables": [
            "temperatura a 2 m (°C)",
            "humedad relativa a 2 m (%)",
            "viento a 10 m (velocidad y dirección)",
        ],
        "forecast_hours_local": [f"{hour:02d}:00" for hour in local_hours],
        "domain": {"lat": list(LAT_RANGE), "lon": list(LON_RANGE), "elevation_m": [low, high]},
        "modes": {
            "completo": f"{modes.get('full', 28)} U-Nets, máxima calidad",
            "rápido": f"{modes.get('fast', 8)} U-Nets, mapas casi iguales en menos tiempo",
        },
        "typical_latency": (
            "segundos: ~7 s de cómputo en modo completo y ~2 s en modo rápido para 9 mapas; una corrida WRF "
            "a 3 km tarda horas"
        ),
        "derived_products": [
            "probabilidad de helada calibrada (sigma 0.8 K)",
            "alertas por área",
            "recomendaciones por actividad",
        ],
    }
