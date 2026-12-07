"""Tests of the agent tools against the LIVE model API (app_modelo).

Run from the repository root with the model API up on MODEL_API_URL (default http://localhost:8000):

    .venv/bin/python -m pytest app/tests/test_tools.py

One forecast is created from app_modelo/examples/request_example.json and deleted at the end.
"""

import json
import os
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import httpx
import pytest

# The tools only need MODEL_API_URL; the database settings are required by Settings but unused here.
os.environ.setdefault("MODEL_API_URL", "http://localhost:8000")
for _name in ("DATABASE_HOST", "DATABASE_USER", "DATABASE_PASSWORD"):
    os.environ.setdefault(_name, "unused-in-tool-tests")

from langchain_core.tools import StructuredTool  # noqa: E402

from app.tools.catalog_tools import get_model_info, list_activities  # noqa: E402
from app.tools.forecast_tools import (  # noqa: E402
    get_activity_recommendation,
    get_area_alerts,
    get_forecast_overview,
    get_frost_risk,
    get_point_forecast,
)
from app.tools.places import find_place  # noqa: E402
from app.tools.tools import TOOLS  # noqa: E402

MODEL_API_URL = os.environ["MODEL_API_URL"]
REQUEST_EXAMPLE = Path(__file__).resolve().parents[2] / "app_modelo" / "examples" / "request_example.json"
MAX_BYTES = 3072
BANNED = ("hackathon", "kaggle", "competencia", "concurso", "leaderboard", "submission")

HUARAZ = (-9.527, -77.528)
HUASCARAN = (-9.122, -77.604)
CARAZ = (-9.048, -77.81)


def _size(result: dict[str, Any]) -> int:
    return len(json.dumps(result, ensure_ascii=False).encode("utf-8"))


def _check_compact(result: dict[str, Any]) -> None:
    """Every tool result must be small JSON without words the assistant must never say."""
    text = json.dumps(result, ensure_ascii=False)
    assert _size(result) < MAX_BYTES, f"{_size(result)} bytes"
    assert not any(word in text.lower() for word in BANNED)


@pytest.fixture(scope="module")
def forecast_id() -> Iterator[str]:
    """Creates one forecast from the request example and deletes it after the module."""
    try:
        httpx.get(f"{MODEL_API_URL}/health", timeout=5).raise_for_status()
    except httpx.HTTPError as error:
        pytest.skip(f"model API not reachable at {MODEL_API_URL}: {error}")
    response = httpx.post(
        f"{MODEL_API_URL}/v1/forecasts",
        content=REQUEST_EXAMPLE.read_bytes(),
        headers={"content-type": "application/json"},
        timeout=300,
    )
    assert response.status_code == 201, response.text[:500]
    created = response.json()["forecast_id"]
    try:
        yield created
    finally:
        deleted = httpx.delete(f"{MODEL_API_URL}/v1/forecasts/{created}", timeout=30)
        assert deleted.status_code == 204, deleted.text


def _api(forecast_id: str, path: str, **params: Any) -> dict[str, Any]:
    response = httpx.get(f"{MODEL_API_URL}/v1/forecasts/{forecast_id}{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


# --- registration and offline tools ---------------------------------------------------------------


def test_tools_registered_with_schemas() -> None:
    names = [tool.__name__ for tool in TOOLS]
    assert names == [
        "find_place",
        "get_forecast_overview",
        "get_point_forecast",
        "get_frost_risk",
        "get_area_alerts",
        "get_activity_recommendation",
        "list_activities",
        "get_model_info",
    ]
    for tool in TOOLS:
        structured = StructuredTool.from_function(tool)
        assert structured.description
    # The injected runtime is hidden from the LLM.
    schema = StructuredTool.from_function(get_frost_risk).tool_call_schema.model_json_schema()["properties"]
    assert set(schema) == {"forecast_id", "threshold_c", "lat", "lon"}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("huaraz", "Huaraz, ciudad"),
        ("Catac", "Cátac"),
        ("laguna 69", "Laguna 69"),
        ("Pastorury", "Glaciar Pastoruri"),
        ("HUASCARAN", "Huascarán Sur, cumbre"),
        ("chavin", "Chavín de Huántar, sitio arqueológico"),
        ("llanganuco", "Lagunas de Llanganuco"),
    ],
)
def test_find_place_fuzzy(query: str, expected: str) -> None:
    result = find_place(query)
    assert result["match"]["name"] == expected
    assert {"lat", "lon", "pixel_elevation_m"} <= set(result["match"])
    _check_compact(result)


def test_find_place_unknown() -> None:
    result = find_place("Lima")
    assert "error" in result and "Huaraz, ciudad" in result["known_places"]


def test_invalid_forecast_ids() -> None:
    assert "Predecir" in get_forecast_overview("")["error"]
    assert "UUID" in get_point_forecast("not-a-uuid", *HUARAZ)["error"]
    assert "no existe" in get_forecast_overview(str(uuid.uuid4()))["error"]


def _runtime(*forecast_ids: str | None) -> SimpleNamespace:
    """A stand-in for the agent's ToolRuntime whose thread holds one screen context per id."""
    messages = [{"role": "user", "content": "hola"}]
    for forecast_id in forecast_ids:
        payload = json.dumps({"forecast_id": forecast_id, "place": "Huaraz, ciudad"})
        messages.append({"role": "user", "content": f"[Contexto de la pantalla] Datos que el usuario ve: {payload}"})
        messages.append({"role": "user", "content": "¿helará?"})
    return SimpleNamespace(state={"messages": messages})


def test_no_screen_forecast_asks_for_predict() -> None:
    made_up = str(uuid.uuid4())
    assert "Predecir" in get_forecast_overview(made_up, runtime=_runtime())["error"]
    assert "Predecir" in get_point_forecast(made_up, *HUARAZ, runtime=_runtime(None))["error"]


# --- catalog ------------------------------------------------------------------------------------


def test_list_activities() -> None:
    result = list_activities()
    _check_compact(result)
    ids = [item["id"] for item in result["activities"]]
    assert ids == ["spraying", "frost_protection", "mountaineering", "drone_flight", "crop_drying", "outdoor_works"]
    spraying = result["activities"][0]
    assert spraying["name"].startswith("Fumigación")
    assert "viento: ideal 1-4 m/s, tolerado 1-5 m/s" in spraying["rules"]


def test_get_model_info() -> None:
    result = get_model_info()
    _check_compact(result)
    assert "70x35 = 2450" in result["output"]
    assert result["forecast_hours_local"] == ["01:00", "04:00", "07:00", "10:00", "13:00", "16:00", "19:00", "22:00"]
    assert "score" not in json.dumps(result).lower()


# --- forecast tools -----------------------------------------------------------------------------


def test_forecast_overview(forecast_id: str) -> None:
    result = get_forecast_overview(forecast_id)
    _check_compact(result)
    assert len(result["hours"]) == 9
    assert result["hours"][0]["local"] == "2024-07-09 19:00"
    assert result["hours"][-1]["local"] == "2024-07-10 19:00"

    full = _api(forecast_id, "", cells="0:0")
    alerts = _api(forecast_id, "/alerts")
    for hour, item, alert in zip(result["hours"], full["forecasts"], alerts["times"], strict=True):
        assert hour["t_min_c"] == round(item["summary"]["t"]["min"] - 273.15, 1)
        assert hour["rh_max"] == round(item["summary"]["rh"]["max"])
        assert hour["frost_area_pct"] == alert["frost"]["area_pct"]
        assert hour["wind_max_ms"] >= 0
    assert result["frost_hours"], "the example day has frost on the high peaks"
    assert result["coldest_pixel"]["value_c"] < 0


def test_made_up_forecast_id_uses_screen_forecast(forecast_id: str) -> None:
    made_up = "00000000-0000-0000-0000-000000000001"
    result = get_forecast_overview(made_up, runtime=_runtime(str(uuid.uuid4()), forecast_id))
    assert result["forecast_id"] == forecast_id
    older = str(uuid.uuid4())
    # An id that was on screen earlier in the thread is respected (here it no longer exists: 404 hint).
    assert "no existe" in get_forecast_overview(older, runtime=_runtime(older, forecast_id))["error"]


def test_point_forecast_matches_point_endpoint(forecast_id: str) -> None:
    result = get_point_forecast(forecast_id, *HUARAZ)
    _check_compact(result)
    raw = _api(forecast_id, "/point", lat=HUARAZ[0], lon=HUARAZ[1])
    assert result["location"]["pixel_elevation_m"] == raw["location"]["elevation_m"] == 3187.2
    assert result["location"]["near"]["name"] == "Huaraz, ciudad"
    assert len(result["hours"]) == len(raw["series"]) == 9
    for hour, item in zip(result["hours"], raw["series"], strict=True):
        assert hour["t_c"] == round(item["t_c"], 1)
        assert hour["rh"] == round(item["rh"])
        assert hour["wind_ms"] == round(item["wind_speed_ms"], 1)
        assert hour["wind_from"].startswith("del ") or hour["wind_from"] == "calma"
    assert result["t_min"]["t_c"] == round(min(item["t_c"] for item in raw["series"]), 1)
    assert result["frost_hours"] == []  # Huaraz city stays above 6 °C on the example day


def test_point_forecast_frost_hours_on_summit(forecast_id: str) -> None:
    result = get_point_forecast(forecast_id, *HUASCARAN)
    assert result["frost_hours"] and all(" " in local for local in result["frost_hours"])


def test_point_forecast_outside_domain(forecast_id: str) -> None:
    result = get_point_forecast(forecast_id, -12.05, -77.04)
    assert "fuera del dominio" in result["error"]


def test_frost_risk_domain_and_site(forecast_id: str) -> None:
    domain = get_frost_risk(forecast_id)
    _check_compact(domain)
    raw = _api(forecast_id, "/frost")
    assert [hour["area_pct"] for hour in domain["hours"]] == [item["area_pct"] for item in raw["times"]]
    assert "site" not in domain

    site = get_frost_risk(forecast_id, threshold_c=2.0, lat=HUASCARAN[0], lon=HUASCARAN[1])
    _check_compact(site)
    raw_site = _api(forecast_id, "/frost", threshold_c=2.0, lat=HUASCARAN[0], lon=HUASCARAN[1])
    assert [hour["site_p"] for hour in site["hours"]] == [item["point"]["p"] for item in raw_site["times"]]
    assert site["site"]["near"]["name"] == "Huascarán Sur, cumbre"
    assert site["site"]["max_p"] == max(item["point"]["p"] for item in raw_site["times"])


def test_frost_risk_invalid_args(forecast_id: str) -> None:
    assert "juntos" in get_frost_risk(forecast_id, lat=HUARAZ[0])["error"]
    assert "fuera del rango" in get_frost_risk(forecast_id, threshold_c=9)["error"]


def test_area_alerts(forecast_id: str) -> None:
    result = get_area_alerts(forecast_id)
    _check_compact(result)
    raw = _api(forecast_id, "/alerts")
    assert result["overall_level"] in {"ninguno", "bajo", "moderado", "alto"}
    assert [hour["frost_pct"] for hour in result["hours"]] == [item["frost"]["area_pct"] for item in raw["times"]]
    worst_frost = min(item["frost"]["worst"]["value"] for item in raw["times"] if item["frost"]["worst"])
    assert result["worst"]["frost"]["value"] == worst_frost
    near = result["worst"]["frost"].get("near")
    assert near is None or near["distance_km"] <= 15

    low = get_area_alerts(forecast_id, wind_ms=8, max_elevation_m=4000)
    _check_compact(low)
    assert low["pixels_considered"] < 2450
    assert "fuera del rango" in get_area_alerts(forecast_id, wind_ms=-1)["error"]


def test_activity_recommendation_spraying(forecast_id: str) -> None:
    result = get_activity_recommendation(forecast_id, *CARAZ, "spraying")
    _check_compact(result)
    raw = _api(forecast_id, "/recommendations", lat=CARAZ[0], lon=CARAZ[1], activity="spraying")
    assert result["summary"] == raw["summary"]
    assert len(result["hours"]) == 9
    assert len(result["best_windows"]) == min(3, len(raw["best_windows"]))
    for window in result["best_windows"]:
        assert window["quality"] in {"ideal", "tolerada"}
    assert result["needs"].startswith("Viento suave")


def test_activity_recommendation_frost_alias(forecast_id: str) -> None:
    result = get_activity_recommendation(forecast_id, *HUASCARAN, "heladas")
    _check_compact(result)
    assert result["activity"]["id"] == "frost_protection"
    raw = _api(forecast_id, "/recommendations", lat=HUASCARAN[0], lon=HUASCARAN[1], activity="frost_protection")
    if raw["act_before_local"]:
        assert result["act_before_local"] == raw["act_before_local"][:16].replace("T", " ")


def test_activity_recommendation_invalid(forecast_id: str) -> None:
    assert "desconocida" in get_activity_recommendation(forecast_id, *CARAZ, "fútbol")["error"]
    assert "fuera del dominio" in get_activity_recommendation(forecast_id, 0, 0, "spraying")["error"]
