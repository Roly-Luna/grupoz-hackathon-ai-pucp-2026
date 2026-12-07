"""Tools of the agent. Each one is a typed function whose docstring the LLM reads to pick it."""

from app.tools.catalog_tools import get_model_info, list_activities
from app.tools.forecast_tools import (
    get_activity_recommendation,
    get_area_alerts,
    get_forecast_overview,
    get_frost_risk,
    get_point_forecast,
)
from app.tools.places import find_place

TOOLS = [
    find_place,
    get_forecast_overview,
    get_point_forecast,
    get_frost_risk,
    get_area_alerts,
    get_activity_recommendation,
    list_activities,
    get_model_info,
]
