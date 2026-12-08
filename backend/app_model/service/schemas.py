"""Request bodies, query and path parameters, and response bodies of the HTTP API.

Request models and parameters (what a client sends) and response models (what the service returns) are kept in
separate sections. Every limit, default and example declared here is accepted by the service.
Field names use the lower-case variable keys of the model: ``rh`` (relative humidity, %), ``t`` (temperature, K),
``u`` and ``v`` (wind components, m/s).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import quote
from uuid import UUID

from fastapi import Path, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from service.core.grid import GFS_SHAPE, LAT_RANGE, LON_RANGE, LOWEST_PIXEL_M, WRF_SHAPE
from service.core.modes import DEFAULT_MODE, FAST_UNETS_PER_FAMILY, ForecastMode
from service.core.recommendations import METHOD, Activity, Status, Variable

GFS_ROWS, GFS_COLS = GFS_SHAPE
WRF_ROWS, WRF_COLS = WRF_SHAPE
MAX_FRAMES = 96
MAX_TARGETS = 32
MIN_DEFAULT_FRAMES = 14
# Frost thresholds accepted by the frost probability endpoints (°C); the sigma was calibrated at 0 and 2 °C.
FROST_THRESHOLD_RANGE: tuple[float, float] = (-5.0, 5.0)
# Illustrative forecast id of the documentation examples: a well-formed UUID that never belongs to a stored forecast.
ILLUSTRATIVE_FORECAST_ID = "00000000-0000-4000-8000-000000000000"
EXAMPLE_FORECAST_URL = f"http://localhost:8000/v1/forecasts/{ILLUSTRATIVE_FORECAST_ID}"
# Approximate coordinates (degrees) of places inside the model domain, offered as named examples of lat and lon.
SITES: dict[str, tuple[str, float, float]] = {
    "huaraz": ("Huaraz, city", -9.527, -77.528),
    "carhuaz": ("Carhuaz, town", -9.282, -77.646),
    "yungay": ("Yungay, town", -9.139, -77.744),
    "caraz": ("Caraz, town", -9.048, -77.810),
    "recuay": ("Recuay, town", -9.722, -77.456),
    "chavin": ("Chavín de Huántar, archaeological site", -9.594, -77.177),
    "huascaran": ("Huascarán Sur, summit", -9.122, -77.604),
    "pastoruri": ("Pastoruri glacier", -9.920, -77.180),
}
# Valid times of the forecast of examples/request_example.json (49 frames from 2024-07-09T12:00:00Z); the first one is
# also the only valid time of the single-frame example of POST /v1/forecasts.
EXAMPLE_VALID_TIMES: tuple[str, ...] = ("2024-07-10T12:00:00Z", "2024-07-10T00:00:00Z", "2024-07-11T00:00:00Z")
EXAMPLE_MAP_QUERY = f"valid_time={quote(EXAMPLE_VALID_TIMES[0])}"
UNITS: dict[str, str] = {"rh": "%", "t": "K", "u": "m/s", "v": "m/s"}
INPUT_RANGES: dict[str, tuple[float, float]] = {
    "rh": (0.0, 105.0),
    "t": (180.0, 340.0),
    "u": (-75.0, 75.0),
    "v": (-75.0, 75.0),
}
DESCRIPTIONS: dict[str, str] = {
    "rh": "Relative humidity at 2 m",
    "t": "Air temperature at 2 m",
    "u": "Wind at 10 m, west-to-east component (positive = blowing towards the east)",
    "v": "Wind at 10 m, south-to-north component (positive = blowing towards the north)",
}

Cell = TypeVar("Cell")
GfsGrid = Annotated[
    list[Annotated[list[Cell], Field(min_length=GFS_COLS, max_length=GFS_COLS)]],
    Field(min_length=GFS_ROWS, max_length=GFS_ROWS),
]
RhValue = Annotated[float, Field(ge=INPUT_RANGES["rh"][0], le=INPUT_RANGES["rh"][1], allow_inf_nan=False)]
TValue = Annotated[float, Field(ge=INPUT_RANGES["t"][0], le=INPUT_RANGES["t"][1], allow_inf_nan=False)]
UValue = Annotated[float, Field(ge=INPUT_RANGES["u"][0], le=INPUT_RANGES["u"][1], allow_inf_nan=False)]
VValue = Annotated[float, Field(ge=INPUT_RANGES["v"][0], le=INPUT_RANGES["v"][1], allow_inf_nan=False)]


def to_utc(value: datetime) -> datetime:
    """Express a datetime in UTC, reading naive values as UTC.

    Args:
        value: Any datetime.

    Returns:
        The same instant as a timezone-aware UTC datetime.
    """
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def whole_hour_utc(value: datetime) -> datetime:
    """Validate that a datetime is a whole hour and express it in UTC.

    Args:
        value: A datetime from the request.

    Returns:
        The value in UTC.

    Raises:
        ValueError: If the value has minutes, seconds or microseconds.
    """
    utc = to_utc(value)
    if utc.minute or utc.second or utc.microsecond:
        raise ValueError(f"{utc.isoformat()} is not a whole hour")
    return utc


def field_description(variable: str) -> str:
    """Describe one 17 x 13 GFS field of a request frame.

    Args:
        variable: Variable key (``rh``, ``t``, ``u`` or ``v``).

    Returns:
        Meaning, unit, layout and accepted range of the field.
    """
    low, high = INPUT_RANGES[variable]
    return (f"{DESCRIPTIONS[variable]} ({UNITS[variable]}), {GFS_ROWS} rows (row 0 = north) x {GFS_COLS} columns "
            f"(column 0 = west), values in [{low:g}, {high:g}]")


def example_frame() -> dict[str, list[list[float]]]:
    """Build a constant GFS frame used as the OpenAPI example.

    Returns:
        A frame with typical Cordillera Blanca winter values in every cell.
    """
    values = {"rh": 65.0, "t": 283.0, "u": -2.0, "v": 1.5}
    return {name: [[value] * GFS_COLS for _ in range(GFS_ROWS)] for name, value in values.items()}


# ----------------------------------------------------------------------------------------------- requests


class GfsFrame(BaseModel):
    """One hourly GFS frame: the four raw fields on the 17 x 13 GFS grid."""

    model_config = ConfigDict(extra="forbid")

    rh: GfsGrid[RhValue] = Field(description=field_description("rh"))
    t: GfsGrid[TValue] = Field(description=field_description("t"))
    u: GfsGrid[UValue] = Field(description=field_description("u"))
    v: GfsGrid[VValue] = Field(description=field_description("v"))


class GfsInput(BaseModel):
    """Consecutive hourly GFS frames, the only input the model needs."""

    model_config = ConfigDict(extra="forbid")

    start_time: datetime = Field(description="Valid time of the first frame: ISO 8601, whole hour, UTC "
                                             "(naive values are read as UTC)", examples=["2024-07-09T12:00:00Z"])
    frames: list[GfsFrame] = Field(
        min_length=1, max_length=MAX_FRAMES,
        description=f"One frame per consecutive hour, starting at start_time. A single frame is accepted only "
                    f"when target_times lists its hour (the forecast then carries a context warning); without "
                    f"target_times the window needs at least {MIN_DEFAULT_FRAMES} frames, 12 UTC to 01 UTC of the "
                    f"next day (the context of a 00 UTC target). The recommended window is 49 frames, 12 UTC of the "
                    f"previous day to 12 UTC of the next day (examples/request_example.json)",
    )

    @field_validator("start_time")
    @classmethod
    def check_start_time(cls, value: datetime) -> datetime:
        """Require a whole UTC hour.

        Args:
            value: The submitted start time.

        Returns:
            The start time in UTC.
        """
        return whole_hour_utc(value)


class GridCell(BaseModel):
    """A pixel of the 70 x 35 WRF grid."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row: int = Field(ge=0, le=WRF_ROWS - 1, description=f"WRF row, 0 = south, {WRF_ROWS - 1} = north")
    col: int = Field(ge=0, le=WRF_COLS - 1, description=f"WRF column, 0 = west, {WRF_COLS - 1} = east")


class ForecastRequest(BaseModel):
    """Body of ``POST /v1/forecasts``.

    A real request sends the recommended window of 49 hourly frames (12 UTC of the previous day to 12 UTC of the next
    day, see ``examples/request_example.json``) and omits target_times, which gives the 9 hours 2024-07-10T00:00:00Z
    to 2024-07-11T00:00:00Z without warnings. The Swagger example holds a single frame only to show the shape, so its
    forecast comes back with a context warning.
    """

    model_config = ConfigDict(extra="forbid")

    gfs: GfsInput
    target_times: list[datetime] | None = Field(
        default=None, min_length=1, max_length=MAX_TARGETS,
        description="Valid times to predict: ISO 8601 date-times on a whole UTC hour among 00, 03, ..., 21 (naive "
                    "values are read as UTC), each inside the GFS window (start_time to the hour of the last frame). "
                    "A target whose context hours fall outside the window is still predicted, with a warning. "
                    "Default: every such hour of the window that has its full context (see GET /v1/model)",
        examples=[["2024-07-10T12:00:00Z"], ["2024-07-10T00:00:00Z", "2024-07-10T12:00:00Z"]],
    )
    cells: list[GridCell] | None = Field(
        default=None, min_length=1, max_length=WRF_ROWS * WRF_COLS,
        description=f"WRF pixels to return (duplicates are dropped). Default: the full {WRF_ROWS} x {WRF_COLS} grid",
        examples=[[{"row": 35, "col": 17}, {"row": 10, "col": 5}]],
    )
    client_reference: str | None = Field(default=None, max_length=128,
                                         description="Free text stored with the forecast (e.g. your site or job id), "
                                                     "up to 128 characters",
                                         examples=["farm-huaraz-001"])
    mode: ForecastMode = Field(
        default=DEFAULT_MODE,
        description=f"full = every U-Net of the v10b submission (default, the Kaggle model). fast = only the first "
                    f"{FAST_UNETS_PER_FAMILY} standard and the first {FAST_UNETS_PER_FAMILY} initial-condition "
                    f"U-Nets, weights renormalised inside each family; the rest of the recipe is unchanged. The mode "
                    f"is stored with the forecast; GET /v1/model lists the U-Nets of each mode",
        examples=["fast"],
    )

    @field_validator("target_times")
    @classmethod
    def check_target_times(cls, values: list[datetime] | None) -> list[datetime] | None:
        """Require whole UTC hours, drop duplicates and sort.

        Args:
            values: The submitted target times, or None.

        Returns:
            The sorted unique target times in UTC, or None.
        """
        return None if values is None else sorted({whole_hour_utc(value) for value in values})

    @field_validator("cells")
    @classmethod
    def unique_cells(cls, values: list[GridCell] | None) -> list[GridCell] | None:
        """Drop duplicated cells and sort them row by row.

        Args:
            values: The submitted cells, or None.

        Returns:
            The sorted unique cells, or None.
        """
        return None if values is None else sorted(set(values), key=lambda cell: (cell.row, cell.col))


FORECAST_REQUEST_EXAMPLES: dict[str, dict[str, Any]] = {
    "single_frame": {
        "summary": "Single frame + target_times (returns 201 with a context warning)",
        "description": f"One constant GFS frame valid at {EXAMPLE_VALID_TIMES[0]}, target_times with that same hour "
                       f"and two WRF pixels. The forecast is computed and stored (201), with a warning that the "
                       f"context hours of the target are missing, so its values only show the shape of the response. "
                       f"For a real forecast send the 49-frame window of examples/request_example.json (12 UTC of "
                       f"2024-07-09 to 12 UTC of 2024-07-11) and omit target_times.",
        "value": {
            "gfs": {"start_time": EXAMPLE_VALID_TIMES[0], "frames": [example_frame()]},
            "target_times": [EXAMPLE_VALID_TIMES[0]],
            "cells": [{"row": 35, "col": 17}, {"row": 10, "col": 5}],
            "client_reference": "farm-huaraz-001",
        },
    },
    "single_frame_fast": {
        "summary": f"Same, in fast mode ({2 * FAST_UNETS_PER_FAMILY} U-Nets; returns 201 with a context warning)",
        "description": f"The single_frame example with \"mode\": \"fast\": the U-Net share is the mean of the first "
                       f"{FAST_UNETS_PER_FAMILY} standard and the first {FAST_UNETS_PER_FAMILY} initial-condition "
                       f"U-Nets (GET /v1/model, modes) instead of all of them. The response carries \"mode\": "
                       f"\"fast\"; a full forecast has no mode field. For a real fast forecast send "
                       f"examples/request_example.json with \"mode\": \"fast\" added.",
        "value": {
            "gfs": {"start_time": EXAMPLE_VALID_TIMES[0], "frames": [example_frame()]},
            "target_times": [EXAMPLE_VALID_TIMES[0]],
            "cells": [{"row": 35, "col": 17}, {"row": 10, "col": 5}],
            "client_reference": "farm-huaraz-001",
            "mode": ForecastMode.FAST.value,
        },
    },
}


class MapVariable(StrEnum):
    """Variables that can be drawn as a PNG map."""

    RH = "rh"
    T = "t"
    WIND = "wind"


def site_examples(coordinate: Literal["lat", "lon"]) -> dict[str, dict[str, Any]]:
    """Named OpenAPI examples of one coordinate, one per place of ``SITES``.

    Args:
        coordinate: ``lat`` or ``lon``.

    Returns:
        Examples keyed like ``SITES``; pick the same name for lat and lon to get the place.
    """
    index = 1 if coordinate == "lat" else 2
    return {key: {"summary": f"{site[0]} (approximate: {site[1]}, {site[2]})", "value": site[index]}
            for key, site in SITES.items()}


ForecastId = Annotated[UUID, Path(
    description="Identifier returned by POST /v1/forecasts (field forecast_id, also the last part of the Location "
                "header): a UUID of 32 hexadecimal digits in groups 8-4-4-4-12. Create a forecast first and paste "
                "its id; the example only shows the format and answers 404",
    openapi_examples={"format": {"summary": "Illustrative format only (answers 404): paste your own forecast_id",
                                 "value": ILLUSTRATIVE_FORECAST_ID}},
)]
Latitude = Annotated[float, Query(
    ge=LAT_RANGE[0], le=LAT_RANGE[1],
    description=f"Latitude of the site in degrees (negative = south). Accepted: {LAT_RANGE[0]} to {LAT_RANGE[1]}, the "
                f"WRF domain (Cordillera Blanca and Callejón de Huaylas) up to half a pixel beyond its outer pixel "
                f"centres; the nearest pixel is used",
    openapi_examples=site_examples("lat"),
)]
Longitude = Annotated[float, Query(
    ge=LON_RANGE[0], le=LON_RANGE[1],
    description=f"Longitude of the site in degrees (negative = west). Accepted: {LON_RANGE[0]} to {LON_RANGE[1]}, "
                f"the WRF domain up to half a pixel beyond its outer pixel centres; the nearest pixel is used",
    openapi_examples=site_examples("lon"),
)]
ValidTime = Annotated[datetime | None, Query(
    description="Forecast hour to draw: one of the valid times of the forecast (forecasts[i].valid_time or "
                "links.maps[i].valid_time of its body), i.e. a whole UTC hour among 00, 03, ..., 21 inside its "
                "window. ISO 8601 date-time; values without a zone are read as UTC. Default: the first valid time",
    openapi_examples={value: {"summary": f"{value} (forecast of examples/request_example.json"
                                         f"{'; also the single-frame POST example' if i == 0 else ''})",
                              "value": value}
                      for i, value in enumerate(EXAMPLE_VALID_TIMES)},
)]
CellsQuery = Annotated[str | None, Query(
    description=f"WRF pixels to return as comma-separated row:col pairs, row 0 to {WRF_ROWS - 1} (0 = south) and "
                f"column 0 to {WRF_COLS - 1} (0 = west); duplicates are dropped. Default: the full grid",
    openapi_examples={"two_pixels": {"summary": "Pixels 35:17 and 10:5", "value": "35:17,10:5"},
                      "corners": {"summary": "South-west and north-east corners", "value": f"0:0,{WRF_ROWS - 1}:"
                                                                                           f"{WRF_COLS - 1}"}},
)]
ActivityQuery = Annotated[Activity, Query(
    description=f"Activity to plan, one of {', '.join(activity.value for activity in Activity)}; GET /v1/activities "
                f"lists each one with its rules",
)]
FrostThreshold = Annotated[float, Query(
    ge=FROST_THRESHOLD_RANGE[0], le=FROST_THRESHOLD_RANGE[1],
    description=f"Frost threshold in °C: the probability is P(T < threshold_c). Accepted: {FROST_THRESHOLD_RANGE[0]:g} "
                f"to {FROST_THRESHOLD_RANGE[1]:g}. 0 = frost, 2 = frost risk (the two thresholds the probability was "
                f"calibrated and checked on); other values reuse the same sigma",
    openapi_examples={"frost": {"summary": "Frost: P(T < 0 °C) (default)", "value": 0.0},
                      "frost_risk": {"summary": "Frost risk: P(T < 2 °C)", "value": 2.0}},
)]
OptionalLatitude = Annotated[float | None, Query(
    ge=LAT_RANGE[0], le=LAT_RANGE[1],
    description=f"Optional site latitude in degrees, sent together with lon: adds the probability at the nearest WRF "
                f"pixel (location and times[i].point), as GET /v1/forecasts/{{id}}/point picks it. Accepted: "
                f"{LAT_RANGE[0]} to {LAT_RANGE[1]}",
    openapi_examples=site_examples("lat"),
)]
OptionalLongitude = Annotated[float | None, Query(
    ge=LON_RANGE[0], le=LON_RANGE[1],
    description=f"Optional site longitude in degrees, sent together with lat. Accepted: {LON_RANGE[0]} to "
                f"{LON_RANGE[1]}",
    openapi_examples=site_examples("lon"),
)]
MapVariablePath = Annotated[MapVariable, Path(
    description="Map to draw: rh = relative humidity (%), t = temperature (°C), wind = wind speed (m/s) with "
                "direction arrows",
)]


class AlertQuery(BaseModel):
    """Query of ``GET /v1/forecasts/{id}/alerts``: the thresholds of each hazard, echoed in the response."""

    frost_c: float = Field(default=0.0, ge=-30, le=15, description="Frost where the temperature is below frost_c, in "
                                                                   "°C (2 counts the frost-risk hours too)",
                           examples=[0.0, 2.0])
    wind_ms: float = Field(default=12.0, ge=0, le=60, description="Strong wind where the speed is above wind_ms, in "
                                                                  "m/s (8 is the tolerated wind limit of drone_flight)",
                           examples=[12.0, 8.0])
    dry_rh: float = Field(default=20.0, ge=0, le=100, description="Very dry air where the relative humidity is below "
                                                                  "dry_rh, in %",
                          examples=[20.0, 40.0])
    max_elevation_m: float | None = Field(
        default=None, ge=LOWEST_PIXEL_M,
        description=f"Only consider pixels whose terrain height is at or below this value, in metres (e.g. 4000 "
                    f"keeps valleys and farmland). The lowest pixel is at {LOWEST_PIXEL_M} m; a value at or above "
                    f"the highest pixel (GET /v1/model, output.elevation_range_m) keeps every pixel. Default: every "
                    f"pixel",
        examples=[4000.0, 3000.0],
    )


# ---------------------------------------------------------------------------------------------- responses


class ErrorDetail(BaseModel):
    """Body of the errors raised by the service (422 business rules, 404, 503)."""

    message: str
    errors: list[str] = Field(default_factory=list, description="One line per offending item")


class ErrorResponse(BaseModel):
    """Error envelope, as returned by FastAPI."""

    detail: ErrorDetail


class HealthResponse(BaseModel):
    """Body of ``GET /health``."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    database: Literal["ok", "unavailable"]


class ModelRef(BaseModel):
    """Name and version of the model that produced a forecast."""

    name: str
    version: str


class ModelMember(BaseModel):
    """One component of the ensemble and its share of the final blend."""

    name: str
    models: list[str] = Field(description="Models averaged inside this component")
    weight: float = Field(description="Effective weight in the final blend at the hours where it is used")
    hours_utc: str = Field(description="UTC hours where the component is used")
    description: str


class ModeUNet(BaseModel):
    """One U-Net run by an inference mode."""

    name: str
    family: Literal["standard", "ic"] = Field(description="standard, or ic (reads the GFS at 00 UTC of the day)")
    weight: float = Field(description="Weight in the U-Net mean of the mode (the U-Net mean is 0.65 of the 03-21 UTC "
                                      "blend)")


class ModeSpec(BaseModel):
    """An inference mode: which U-Nets form the U-Net mean."""

    name: ForecastMode
    default: bool = Field(description="Whether POST /v1/forecasts uses it when the body has no mode")
    description: str
    unet_count: int = Field(description="Number of U-Nets the mode runs")
    unets: list[ModeUNet] = Field(description="The U-Nets, in members.json order, with their weight")


class ContextRequirement(BaseModel):
    """GFS hours around a target hour that the model reads."""

    context_hours_before: int = Field(ge=0)
    context_hours_after: int = Field(ge=0)
    needs_full_utc_day: bool = Field(description="Whether the 24 frames of the target's UTC day are used")


class InputRequirements(ContextRequirement):
    """Context the target hours need, as declared by the forecaster; the inherited fields apply to 03-21 UTC."""

    target_hours_utc: list[int]
    context_00_utc: ContextRequirement = Field(description="Context of the 00 UTC targets, served by the 00 UTC map "
                                                           "only")


class ModelDescription(BaseModel):
    """Contract of ``Forecaster.model_card()``: what the model says about itself."""

    name: str
    version: str
    description: str
    kaggle_public_score: float
    recipe: str
    members: list[ModelMember]
    modes: list[ModeSpec]
    input_requirements: InputRequirements


class VariableSpec(BaseModel):
    """Name, unit and meaning of one variable."""

    name: str
    unit: str
    description: str
    valid_range: tuple[float, float] | None = Field(default=None, description="Accepted input range")


class GfsGridSpec(BaseModel):
    """The 17 x 13 GFS input grid."""

    rows: int
    cols: int
    row_order: Literal["north_to_south"] = "north_to_south"
    col_order: Literal["west_to_east"] = "west_to_east"
    lats: list[float]
    lons: list[float]


class WrfGridSpec(BaseModel):
    """The 70 x 35 WRF output grid."""

    rows: int
    cols: int
    row_order: Literal["south_to_north"] = "south_to_north"
    col_order: Literal["west_to_east"] = "west_to_east"
    lats: list[float]
    lons: list[float]


class InputSpec(BaseModel):
    """What a client must send."""

    grid: GfsGridSpec = Field(description="The GFS grid of every frame, with the latitude of each row and the "
                                          "longitude of each column")
    variables: list[VariableSpec] = Field(description="The four fields of a frame, with unit and accepted range")
    frames: str = Field(description="Layout of gfs.frames in the POST body")
    max_frames: int = Field(description="Most frames accepted in one request")
    target_hours_utc: list[int] = Field(description="UTC hours that can be predicted (target_times)")
    context_hours_before: int = Field(description="Hours before a 03-21 UTC target that it uses")
    context_hours_after: int = Field(description="Hours after a 03-21 UTC target that it uses")
    needs_full_utc_day: bool = Field(description="Whether a 03-21 UTC target uses the 24 frames of its UTC day")
    context_00_utc: ContextRequirement = Field(description="Context of the 00 UTC targets")
    recommended_window: str = Field(description="GFS window that gives every target of a day its full context")


class OutputSpec(BaseModel):
    """What the service returns."""

    grid: WrfGridSpec = Field(description="The WRF grid of every predicted map, with the latitude of each row and the "
                                          "longitude of each column (pixel centres)")
    variables: list[VariableSpec] = Field(description="The four predicted fields (valid_range is null)")
    elevation_range_m: tuple[float, float] = Field(description="Terrain height of the lowest and highest pixel, in "
                                                               "metres")


class ModelCardResponse(BaseModel):
    """Body of ``GET /v1/model``."""

    name: str = Field(description="Model name, also stored with every forecast (model.name)")
    version: str = Field(description="Model version, also stored with every forecast (model.version)")
    description: str = Field(description="What the model does, in one paragraph")
    kaggle_public_score: float = Field(description="Public leaderboard score of the Kaggle submission it reproduces")
    recipe: str = Field(description="How the members are blended at 03-21 UTC and at 00 UTC")
    members: list[ModelMember] = Field(description="Components of the ensemble and their weights (full mode)")
    modes: list[ModeSpec] = Field(description="Values of the mode field of POST /v1/forecasts and the U-Nets each one "
                                              "runs")
    input: InputSpec = Field(description="What POST /v1/forecasts expects")
    output: OutputSpec = Field(description="What a forecast returns")


class ValueSummary(BaseModel):
    """Minimum, mean and maximum of a field over the full grid."""

    min: float
    mean: float
    max: float


class FieldSummary(BaseModel):
    """Per-variable summary of one forecast hour."""

    rh: ValueSummary
    t: ValueSummary
    u: ValueSummary
    v: ValueSummary


class GridFields(BaseModel):
    """The four predicted maps, each 70 rows (row 0 = south) x 35 columns (column 0 = west)."""

    rh: list[list[float]]
    t: list[list[float]]
    u: list[list[float]]
    v: list[list[float]]


class CellForecast(BaseModel):
    """Predicted values at one WRF pixel."""

    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float
    rh: float
    t: float
    u: float
    v: float


class ForecastFrame(BaseModel):
    """The prediction for one valid time: a full grid or the requested cells."""

    valid_time: datetime
    summary: FieldSummary
    grid: GridFields | None = None
    cells: list[CellForecast] | None = None


class InputWindow(BaseModel):
    """The GFS window the forecast was computed from."""

    start_time: datetime
    end_time: datetime
    hours: int


class MapLinks(BaseModel):
    """Absolute URLs of the three PNG maps of one valid time, ready for ``<img src>``."""

    valid_time: datetime
    rh: str = Field(description="Relative humidity map")
    t: str = Field(description="Temperature map (°C)")
    wind: str = Field(description="Wind speed and direction map")


class ForecastLinks(BaseModel):
    """Absolute URLs of the stored forecast and of the products derived from it.

    URLs are built from the base URL of the request. ``point`` and ``recommendations`` are templates: replace
    ``{lat}``, ``{lon}`` and ``{activity}`` before calling them. The example is illustrative: its id is a placeholder
    that answers 404, so use the links of your own POST response.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "self": EXAMPLE_FORECAST_URL,
        "maps": [{
            "valid_time": EXAMPLE_VALID_TIMES[0],
            "rh": f"{EXAMPLE_FORECAST_URL}/maps/rh.png?{EXAMPLE_MAP_QUERY}",
            "t": f"{EXAMPLE_FORECAST_URL}/maps/t.png?{EXAMPLE_MAP_QUERY}",
            "wind": f"{EXAMPLE_FORECAST_URL}/maps/wind.png?{EXAMPLE_MAP_QUERY}",
        }],
        "point": f"{EXAMPLE_FORECAST_URL}/point?lat={{lat}}&lon={{lon}}",
        "alerts": f"{EXAMPLE_FORECAST_URL}/alerts",
        "recommendations": f"{EXAMPLE_FORECAST_URL}/recommendations?activity={{activity}}&lat={{lat}}&lon={{lon}}",
        "activities": "http://localhost:8000/v1/activities",
    }]})

    self: str = Field(description="This forecast (GET to read it again, DELETE to remove it)")
    maps: list[MapLinks] = Field(description="One entry per valid time, in the order of forecasts")
    point: str = Field(description="Site time series; URL template with {lat} and {lon}")
    alerts: str = Field(description="Area alerts with the default thresholds")
    recommendations: str = Field(description="Activity planning; URL template with {activity}, {lat} and {lon}")
    activities: str = Field(description="Catalogue of the activities accepted by recommendations")


class ForecastResponse(BaseModel):
    """Body of ``POST /v1/forecasts`` and ``GET /v1/forecasts/{id}``."""

    forecast_id: UUID
    created_at: datetime
    model: ModelRef
    client_reference: str | None = None
    mode: ForecastMode | None = Field(default=None, description="fast when the forecast was made in fast mode; absent "
                                                                "for full forecasts (the default)")
    input: InputWindow
    latency_ms: float
    units: dict[str, str] = Field(default_factory=lambda: dict(UNITS))
    grid: WrfGridSpec | None = Field(default=None, description="Present when the full grid is returned")
    warnings: list[str] = Field(default_factory=list)
    forecasts: list[ForecastFrame]
    links: ForecastLinks


class PointLocation(BaseModel):
    """The WRF pixel nearest to the requested coordinates."""

    requested_lat: float
    requested_lon: float
    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float
    distance_km: float


class PointConditions(BaseModel):
    """Weather at the pixel for one valid time, in units ready for a site operator."""

    valid_time: datetime
    t_k: float
    t_c: float
    rh: float
    dew_point_c: float
    wind_speed_ms: float
    wind_direction_deg: float = Field(description="Direction the wind blows from, clockwise from north")
    u: float
    v: float


class PointResponse(BaseModel):
    """Body of ``GET /v1/forecasts/{id}/point``."""

    forecast_id: UUID
    model: ModelRef
    location: PointLocation
    series: list[PointConditions]


class WorstPixel(BaseModel):
    """The most extreme pixel of a hazard."""

    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float
    value: float
    unit: str


class HazardSummary(BaseModel):
    """How much of the area is under one hazard."""

    pixels: int
    area_pct: float
    worst: WorstPixel | None = None


AlertLevel = Literal["none", "low", "moderate", "high"]


class AlertFrame(BaseModel):
    """The three hazards at one valid time."""

    valid_time: datetime
    level: AlertLevel
    frost: HazardSummary
    strong_wind: HazardSummary
    dry_air: HazardSummary


class AlertsResponse(BaseModel):
    """Body of ``GET /v1/forecasts/{id}/alerts``."""

    forecast_id: UUID
    model: ModelRef
    thresholds: AlertQuery
    pixels_considered: int
    rules: str
    overall_level: AlertLevel
    times: list[AlertFrame]


class FrostCalibrationInfo(BaseModel):
    """The calibration behind the frost probability."""

    sigma_k: float = Field(description="Standard deviation of the temperature error put around the v10b temperature, "
                                       "in K; one value for every hour and pixel")
    calibrated_thresholds_c: list[float] = Field(description="Thresholds (°C) sigma_k was fitted and checked on")
    fitted_on: str = Field(description="Validation cut sigma_k was fitted on (near = 17-30 Jun 2024)")
    checked_on: str = Field(description="Validation cut it was checked on, never used to fit it (far = 1-30 Jun "
                                        "2024)")


class FrostPixel(BaseModel):
    """The pixel with the highest frost probability of an hour (the coldest one)."""

    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float
    t_c: float = Field(description="Predicted temperature (°C)")


class FrostValue(BaseModel):
    """Predicted temperature and frost probability at the site pixel."""

    t_c: float = Field(description="Predicted temperature (°C)")
    p: float = Field(ge=0, le=1, description="Probability that T < threshold_c")


class FrostCell(BaseModel):
    """Predicted temperature and frost probability at one requested WRF pixel."""

    row: int
    col: int
    lat: float
    lon: float
    elevation_m: float
    t_c: float = Field(description="Predicted temperature (°C)")
    p: float = Field(ge=0, le=1, description="Probability that T < threshold_c")


class FrostFrame(BaseModel):
    """Frost probability over the domain at one valid time."""

    valid_time: datetime
    pixels: int = Field(description="Pixels with p >= decision_p (those whose predicted T is at or below "
                                    "threshold_c)")
    area_pct: float = Field(description="pixels over the 2450 pixels of the domain, in %")
    expected_area_pct: float = Field(description="Mean p over the 2450 pixels, in %: the expected frozen share of the "
                                                 "domain")
    max_p: float = Field(ge=0, le=1, description="Highest probability of the hour")
    max_pixel: FrostPixel = Field(description="Where max_p is reached")
    point: FrostValue | None = Field(default=None, description="At the pixel nearest to lat/lon; present only when "
                                                               "they are sent")
    cells: list[FrostCell] | None = Field(default=None, description="The requested cells, sorted by row and column; "
                                                                    "present only when cells is sent")


class FrostResponse(BaseModel):
    """Body of ``GET /v1/forecasts/{id}/frost``: frost probability from the stored temperature maps.

    The example is a real response of the v10b model for 2024-07-10 (``examples/request_example.json``) with
    ``threshold_c=2``, ``cells=35:17,10:5`` and the 4371.5 m site of the recommendations example, with ``times`` cut
    to its 06 and 09 UTC entries; its forecast_id is the illustrative placeholder (404).
    """

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "forecast_id": ILLUSTRATIVE_FORECAST_ID,
        "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
        "threshold_c": 2.0,
        "decision_p": 0.5,
        "method": "p = Phi((threshold_c - T_c) / sigma_k): T_c is the v10b temperature of the pixel in °C, Phi the "
                  "standard normal CDF and sigma_k = 0.8 K, one value for every hour and pixel, fitted on the near "
                  "validation cut and checked on the far cut at 0 °C and 2 °C; other thresholds reuse the same "
                  "sigma. A pixel counts as frost when p >= 0.5, i.e. when T_c <= threshold_c.",
        "calibration": {"sigma_k": 0.8, "calibrated_thresholds_c": [0.0, 2.0], "fitted_on": "near",
                        "checked_on": "far"},
        "location": {"requested_lat": -9.86, "requested_lon": -77.514, "row": 15, "col": 19, "lat": -9.85961,
                     "lon": -77.51363, "elevation_m": 4371.5, "distance_km": 0.059},
        "times": [
            {"valid_time": "2024-07-10T06:00:00Z", "pixels": 483, "area_pct": 19.71, "expected_area_pct": 19.86,
             "max_p": 1.0, "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863,
                                         "elevation_m": 4998.0, "t_c": -6.71},
             "point": {"t_c": 0.11, "p": 0.991},
             "cells": [{"row": 10, "col": 5, "lat": -9.99448, "lon": -77.89632, "elevation_m": 731.1, "t_c": 13.21,
                        "p": 0.0},
                       {"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "t_c": 10.07,
                        "p": 0.0}]},
            {"valid_time": "2024-07-10T09:00:00Z", "pixels": 660, "area_pct": 26.94, "expected_area_pct": 26.25,
             "max_p": 1.0, "max_pixel": {"row": 44, "col": 20, "lat": -9.07741, "lon": -77.4863,
                                         "elevation_m": 4998.0, "t_c": -7.76},
             "point": {"t_c": -0.66, "p": 1.0},
             "cells": [{"row": 10, "col": 5, "lat": -9.99448, "lon": -77.89632, "elevation_m": 731.1, "t_c": 12.15,
                        "p": 0.0},
                       {"row": 35, "col": 17, "lat": -9.32016, "lon": -77.5683, "elevation_m": 3080.9, "t_c": 9.23,
                        "p": 0.0}]},
        ],
    }]})

    forecast_id: UUID
    model: ModelRef
    threshold_c: float = Field(description="The threshold of the request: p = P(T < threshold_c)")
    decision_p: float = Field(description="Probability from which a pixel counts as frost in pixels and area_pct")
    method: str = Field(description="How p is computed")
    calibration: FrostCalibrationInfo
    location: PointLocation | None = Field(default=None, description="The pixel used for lat/lon; present only when "
                                                                     "they are sent")
    times: list[FrostFrame]


class ActivityRef(BaseModel):
    """Identifier and name of an activity."""

    id: Activity
    name: str


class SiteValues(BaseModel):
    """The values the activity rules read at one valid time."""

    t_c: float = Field(description="Air temperature (°C)")
    rh: float = Field(description="Relative humidity (%)")
    wind_speed_ms: float = Field(description="Wind speed (m/s)")
    wind_chill_c: float = Field(description="Wind chill (°C); equals t_c when T > 10 °C or wind < 4.8 km/h")


class ActivityHour(BaseModel):
    """One valid time judged for the activity."""

    valid_time: datetime = Field(description="UTC")
    local_time: datetime = Field(description="America/Lima (UTC-5)")
    score: float = Field(ge=0, le=1, description="0 when a rule fails, otherwise the mean of the rule scores "
                                                 "(ideal 1, tolerated 0.5)")
    status: Status = Field(description="good = every rule ideal, fair = every rule at least tolerated, poor = some "
                                       "rule fails")
    conditions: SiteValues
    reasons: list[str] = Field(description="One line per rule: label, value, unit and ✓ ideal / ~ tolerated / "
                                           "✗ failed, e.g. 'viento 2.1 m/s ✓'")


class ActivityWindow(BaseModel):
    """Consecutive valid times (3 h apart) of the same quality."""

    start: datetime = Field(description="First valid time of the window (UTC)")
    end: datetime = Field(description="Last valid time of the window (UTC)")
    start_local: datetime = Field(description="start in America/Lima (UTC-5)")
    end_local: datetime = Field(description="end in America/Lima (UTC-5)")
    slots: int = Field(description="Number of forecast valid times in the window")
    quality: Status = Field(description="good, or fair when no valid time is good")
    score: float = Field(description="Mean score of its valid times")


class AvoidHour(BaseModel):
    """A valid time whose status is poor, with the rules that fail."""

    valid_time: datetime = Field(description="UTC")
    local_time: datetime = Field(description="America/Lima (UTC-5)")
    reasons: list[str] = Field(description="The failed rules, e.g. 'helada -1.3 °C ✗'")


class RecommendationsResponse(BaseModel):
    """Body of ``GET /v1/forecasts/{id}/recommendations``: rule-based heuristics, not a trained model.

    The example is a real response of the v10b model for 2024-07-10 (``examples/request_example.json``) at a 4371.5 m
    site, with ``times`` cut to its first four entries; its forecast_id is the illustrative placeholder (404).
    """

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "forecast_id": ILLUSTRATIVE_FORECAST_ID,
        "model": {"name": "jadnet-v10b", "version": "2026.12.05"},
        "activity": {"id": "frost_protection", "name": "Protección de cultivos y ganado ante heladas"},
        "method": METHOD,
        "location": {"requested_lat": -9.86, "requested_lon": -77.514, "row": 15, "col": 19, "lat": -9.85961,
                     "lon": -77.51363, "elevation_m": 4371.5, "distance_km": 0.059},
        "summary": "Helada prevista desde el 10/07 a las 04:00 hora de Lima (mínima -0.7 °C, con riesgo desde el "
                   "09/07 a las 22:00): proteja cultivos y ganado antes de esa hora.",
        "act_before": "2024-07-10T09:00:00Z",
        "act_before_local": "2024-07-10T04:00:00-05:00",
        "best_windows": [
            {"start": "2024-07-10T15:00:00Z", "end": "2024-07-11T00:00:00Z", "start_local": "2024-07-10T10:00:00-05:00",
             "end_local": "2024-07-10T19:00:00-05:00", "slots": 4, "quality": "good", "score": 1.0},
            {"start": "2024-07-10T00:00:00Z", "end": "2024-07-10T00:00:00Z", "start_local": "2024-07-09T19:00:00-05:00",
             "end_local": "2024-07-09T19:00:00-05:00", "slots": 1, "quality": "good", "score": 1.0},
        ],
        "avoid": [
            {"valid_time": "2024-07-10T09:00:00Z", "local_time": "2024-07-10T04:00:00-05:00",
             "reasons": ["helada -0.7 °C ✗"]},
            {"valid_time": "2024-07-10T12:00:00Z", "local_time": "2024-07-10T07:00:00-05:00",
             "reasons": ["helada -0.2 °C ✗"]},
        ],
        "times": [
            {"valid_time": "2024-07-10T00:00:00Z", "local_time": "2024-07-09T19:00:00-05:00", "score": 1.0,
             "status": "good", "conditions": {"t_c": 7.26, "rh": 74.4, "wind_speed_ms": 1.34, "wind_chill_c": 6.7},
             "reasons": ["sin riesgo de helada 7.3 °C ✓"]},
            {"valid_time": "2024-07-10T03:00:00Z", "local_time": "2024-07-09T22:00:00-05:00", "score": 0.5,
             "status": "fair", "conditions": {"t_c": 1.21, "rh": 84.6, "wind_speed_ms": 2.05, "wind_chill_c": -1.12},
             "reasons": ["riesgo de helada 1.2 °C ~"]},
            {"valid_time": "2024-07-10T06:00:00Z", "local_time": "2024-07-10T01:00:00-05:00", "score": 0.5,
             "status": "fair", "conditions": {"t_c": 0.11, "rh": 89.9, "wind_speed_ms": 2.29, "wind_chill_c": -2.69},
             "reasons": ["riesgo de helada 0.1 °C ~"]},
            {"valid_time": "2024-07-10T09:00:00Z", "local_time": "2024-07-10T04:00:00-05:00", "score": 0.0,
             "status": "poor", "conditions": {"t_c": -0.66, "rh": 86.8, "wind_speed_ms": 2.69, "wind_chill_c": -4.02},
             "reasons": ["helada -0.7 °C ✗"]},
        ],
    }]})

    forecast_id: UUID
    model: ModelRef
    activity: ActivityRef
    method: str = Field(description="How the rules are applied")
    location: PointLocation
    summary: str = Field(description="One sentence in Spanish")
    act_before: datetime | None = Field(default=None, description="frost_protection only: first valid time with "
                                                                  "frost (T < 0 °C), or with frost risk (T < 2 °C) "
                                                                  "when there is no frost (UTC)")
    act_before_local: datetime | None = Field(default=None, description="act_before in America/Lima (UTC-5)")
    best_windows: list[ActivityWindow] = Field(description="Best first: most valid times, then highest score, then "
                                                           "earliest")
    avoid: list[AvoidHour]
    times: list[ActivityHour]


class RuleSpec(BaseModel):
    """One rule of an activity; bounds are inclusive and null leaves a bound open.

    The response always sends the four bounds, with null for an open one.
    """

    variable: Variable
    unit: str
    label: str
    ideal_min: float | None = Field(description="Lowest ideal value, or null when there is no lower bound")
    ideal_max: float | None = Field(description="Highest ideal value, or null when there is no upper bound")
    tolerated_min: float | None = Field(description="Lowest tolerated value, or null when there is no lower bound")
    tolerated_max: float | None = Field(description="Highest tolerated value, or null when there is no upper bound")


class ActivitySpec(BaseModel):
    """An activity of the catalogue."""

    id: Activity
    name: str
    for_whom: str
    looks_for: str
    rules: list[RuleSpec]


class ActivitiesResponse(BaseModel):
    """Body of ``GET /v1/activities``; the example is the real first entry of the six activities."""

    model_config = ConfigDict(json_schema_extra={"examples": [{
        "method": METHOD,
        "activities": [{
            "id": "spraying",
            "name": "Fumigación y aplicación de agroquímicos",
            "for_whom": "Agricultores, cooperativas y técnicos agrícolas",
            "looks_for": "Viento suave sin calma (evita deriva e inversión), temperatura templada, humedad media "
                         "y sin helada",
            "rules": [
                {"variable": "wind_speed_ms", "unit": "m/s", "label": "viento", "ideal_min": 1.0, "ideal_max": 4.0,
                 "tolerated_min": 1.0, "tolerated_max": 5.0},
                {"variable": "t_c", "unit": "°C", "label": "temperatura", "ideal_min": 10.0, "ideal_max": 25.0,
                 "tolerated_min": 8.0, "tolerated_max": 28.0},
                {"variable": "rh", "unit": "%", "label": "humedad", "ideal_min": 50.0, "ideal_max": 80.0,
                 "tolerated_min": 40.0, "tolerated_max": 85.0},
                {"variable": "t_c", "unit": "°C", "label": "sin helada", "ideal_min": 0.0, "ideal_max": None,
                 "tolerated_min": 0.0, "tolerated_max": None},
            ],
        }],
    }]})

    method: str
    activities: list[ActivitySpec]


class LiveForecastRequest(BaseModel):
    """Body of ``POST /v1/forecasts/live``: the same options as ``POST /v1/forecasts`` without ``gfs``.

    The service takes the GFS frames from its cached Open-Meteo download (``GET /v1/gfs/latest``): the recommended
    49-hour window of ``day``.
    """

    model_config = ConfigDict(extra="forbid")

    day: date | None = Field(
        default=None,
        description="UTC day D to forecast (00 UTC of D to 00 UTC of D+1, i.e. 19:00 of D-1 to 19:00 of D in Lima); "
                    "one of the days listed by GET /v1/gfs/latest. Default: the night that starts this evening in "
                    "Lima (Lima today + 1), or the nearest available day",
        examples=[None],
    )
    target_times: list[datetime] | None = Field(
        default=None, min_length=1, max_length=MAX_TARGETS,
        description="As in POST /v1/forecasts; each must lie inside the 49-hour window of day",
    )
    cells: list[GridCell] | None = Field(default=None, min_length=1, max_length=WRF_ROWS * WRF_COLS,
                                         description="As in POST /v1/forecasts. Default: the full grid")
    client_reference: str | None = Field(default=None, max_length=128,
                                         description="As in POST /v1/forecasts. Default: gfs-live <day> <download>")
    mode: ForecastMode = Field(default=DEFAULT_MODE, description="As in POST /v1/forecasts")


class LiveGfsResponse(BaseModel):
    """Body of ``GET /v1/gfs/latest``: the cached GFS forecast from Open-Meteo, in the model's input layout."""

    source: str = Field(description="Where the frames come from")
    fetched_at: datetime = Field(description="When they were downloaded from Open-Meteo (UTC)")
    stale: bool = Field(description="True when the download is older than the refresh age because Open-Meteo "
                                    "failed or is slow; the frames are still a real GFS forecast, only older")
    warning: str | None = Field(default=None, description="Why the download is stale, when it is")
    start_time: datetime = Field(description="Valid time of the first frame (UTC)")
    end_time: datetime = Field(description="Valid time of the last frame (UTC)")
    hours: int = Field(description="Number of consecutive hourly frames")
    shape: list[int] = Field(description="[hours, 17, 13, 4]")
    variables: list[str] = Field(description="Channel order: rh (%), t (K), u (m/s), v (m/s)")
    layout: str = Field(description="Byte layout of data")
    days: list[date] = Field(description="UTC days with the full 49-hour window (POST /v1/forecasts/live day)")
    default_day: date | None = Field(description="The day POST /v1/forecasts/live uses when none is given")
    data: str = Field(description="Base64 of the float32 little-endian cube, C order (hour, row, col, variable)")


# Response models with an OpenAPI example; main.py restores them after FastAPI drops their null values.
EXAMPLE_MODELS: tuple[type[BaseModel], ...] = (ForecastLinks, RecommendationsResponse, ActivitiesResponse,
                                               FrostResponse)
