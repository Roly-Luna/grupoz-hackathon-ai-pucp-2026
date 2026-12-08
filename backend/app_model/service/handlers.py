"""Request -> processing -> response orchestration of every endpoint.

Each public function serves one endpoint of ``service/api.py``: it validates what pydantic cannot (rules that depend
on the model, such as the context a target hour needs), runs the forecaster or reads the repository, and builds the
response. Business errors are raised as ``HTTPException`` with an ``ErrorDetail`` body.

Stored forecasts never change, so every GET of a stored forecast or of a product derived from it is sent with
``Cache-Control: public, max-age=31536000, immutable`` and an ``ETag``, and answers ``304`` to a matching
``If-None-Match`` without rebuilding the body. ``POST`` responses are ``no-store``.
"""

from __future__ import annotations

import base64
import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi import HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from service import API_VERSION
from service.core.grid import VARIABLES, StaticGrid
from service.core.live_gfs import SOURCE as LIVE_SOURCE
from service.core.live_gfs import LiveGfs, LiveGfsProvider, LiveGfsUnavailableError, default_day
from service.core.modes import DEFAULT_MODE, ForecastMode
from service.core.products import (
    ALERT_RULES,
    FROST_DECISION_P,
    KELVIN,
    T,
    AlertThresholds,
    FrostCalibration,
    Hazard,
    Pixel,
    considered_mask,
    distance_km,
    frost_probability,
    highest_level,
    hour_alerts,
    hour_frost,
    nearest_pixel,
    pixel_at,
    site_conditions,
)
from service.core.recommendations import (
    ACTIVITIES,
    METHOD,
    VARIABLE_UNITS,
    Activity,
    ActivityProfile,
    Slot,
    recommend,
)
from service.core.render import render_map, render_probability_map
from service.core.timeline import GfsSeries
from service.repository import ForecastRecord, ForecastRepository, StorageUnavailableError
from service.schemas import (
    DESCRIPTIONS,
    GFS_COLS,
    GFS_ROWS,
    INPUT_RANGES,
    MAX_FRAMES,
    UNITS,
    WRF_COLS,
    WRF_ROWS,
    ActivitiesResponse,
    ActivityHour,
    ActivityRef,
    ActivitySpec,
    ActivityWindow,
    AlertFrame,
    AlertQuery,
    AlertsResponse,
    AvoidHour,
    CellForecast,
    ContextRequirement,
    ErrorDetail,
    ErrorResponse,
    FieldSummary,
    ForecastFrame,
    ForecastLinks,
    ForecastRequest,
    ForecastResponse,
    FrostCalibrationInfo,
    FrostCell,
    FrostFrame,
    FrostPixel,
    FrostResponse,
    FrostValue,
    GfsGridSpec,
    GfsInput,
    GridFields,
    HazardSummary,
    HealthResponse,
    InputRequirements,
    InputSpec,
    InputWindow,
    LiveForecastRequest,
    LiveGfsResponse,
    MapLinks,
    MapVariable,
    ModelCardResponse,
    ModelDescription,
    ModelRef,
    OutputSpec,
    PointConditions,
    PointLocation,
    PointResponse,
    RecommendationsResponse,
    RuleSpec,
    SiteValues,
    ValueSummary,
    VariableSpec,
    WorstPixel,
    WrfGridSpec,
    to_utc,
)

DECIMALS = 3
ONE_HOUR = pd.Timedelta(hours=1)
JSON_MEDIA_TYPE = "application/json"
PNG_MEDIA_TYPE = "image/png"
CACHE_IMMUTABLE = "public, max-age=31536000, immutable"
CACHE_NO_STORE = "no-store"
RECOMMENDED_WINDOW = ("From 12 UTC of the previous day to 12 UTC of the next day (49 hourly frames): it gives the 8 "
                      "three-hourly targets (00, 03, ..., 21 UTC) of the day, and 00 UTC of the next day, their full "
                      "context.")
FRAMES_LAYOUT = ("One frame per consecutive hour starting at start_time; each frame holds the four fields rh, t, u, "
                 "v as 17 x 13 lists (row 0 = north, column 0 = west), the layout of X in train.npz.")


class Forecaster(Protocol):
    """The model runtime the handlers depend on (``core.blend.V10bForecaster`` in production).

    Attributes:
        grid: Static fields of the domain (terrain height and the coordinates of both grids).
        frost: Width of the temperature error used to turn the predicted T into a frost probability.
    """

    grid: StaticGrid
    frost: FrostCalibration

    def model_card(self) -> dict[str, Any]:
        """Describe the model.

        Returns:
            A dictionary that validates as ``schemas.ModelDescription``: name, version, description,
            kaggle_public_score, recipe, members (name, models, weight, hours_utc, description), modes (name,
            default, description, unet_count, unets) and input_requirements (context_hours_before,
            context_hours_after, needs_full_utc_day, target_hours_utc, context_00_utc).
        """
        ...

    def predict(self, series: GfsSeries, targets: list[pd.Timestamp],
                mode: ForecastMode = DEFAULT_MODE) -> np.ndarray:
        """Predict the WRF maps of the target hours.

        Args:
            series: The hourly GFS frames sent by the client.
            targets: Valid times to predict (UTC, timezone-naive), all inside the series, increasing.
            mode: ``full`` (every U-Net) or ``fast`` (a subset of them).

        Returns:
            Maps of shape (len(targets), 4, 70, 35), float32, channels rh (%), t (K), u, v (m/s), row 0 = south.
        """
        ...


def http_error(code: int, message: str, errors: list[str] | None = None) -> HTTPException:
    """Build an HTTP error whose body is an ``ErrorDetail``.

    Args:
        code: HTTP status code.
        message: Summary of the problem.
        errors: One line per offending item.

    Returns:
        The exception to raise.
    """
    return HTTPException(code, detail=ErrorDetail(message=message, errors=errors or []).model_dump())


def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """Answer a request that failed pydantic validation with the same ``ErrorDetail`` body as the business rules.

    Args:
        request: The rejected request (unused; required by the FastAPI exception-handler signature).
        error: The validation failure with one entry per offending item.

    Returns:
        A 422 response whose ``detail.errors`` holds one ``<location>: <message>`` line per item, e.g.
        ``body.gfs.frames.3.rh: List should have at least 17 items after validation, not 16``.
    """
    lines = [f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()]
    body = ErrorResponse(detail=ErrorDetail(message="Invalid request", errors=lines))
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=body.model_dump())


def naive_utc(value: datetime) -> pd.Timestamp:
    """Convert a datetime to the timezone-naive UTC timestamps used by the model runtime.

    Args:
        value: Any datetime (naive values are read as UTC).

    Returns:
        The naive UTC timestamp.
    """
    return pd.Timestamp(to_utc(value)).tz_convert(None)


def aware_utc(value: pd.Timestamp) -> datetime:
    """Convert a naive UTC timestamp to an aware UTC datetime.

    Args:
        value: Naive UTC timestamp.

    Returns:
        The aware datetime.
    """
    return value.tz_localize(UTC).to_pydatetime()


def iso(value: pd.Timestamp) -> str:
    """Format a naive UTC timestamp for messages.

    Args:
        value: Naive UTC timestamp.

    Returns:
        ISO 8601 text with a ``Z`` suffix, e.g. ``2024-07-10T21:00:00Z``.
    """
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def json_bytes(body: BaseModel, exclude_none: bool = False) -> bytes:
    """Serialize a response body.

    Args:
        body: The response model.
        exclude_none: Whether to leave out fields whose value is None.

    Returns:
        The JSON document.
    """
    return body.model_dump_json(exclude_none=exclude_none).encode()


def entity_tag(request: Request, record: ForecastRecord) -> str:
    """Strong ETag of a representation of a stored forecast.

    A stored forecast never changes, so a representation depends only on the forecast, the full request URL (host
    included, because bodies hold absolute links; query included) and the API version.

    Args:
        request: The incoming request.
        record: The forecast it reads.

    Returns:
        The quoted entity tag.
    """
    key = f"{API_VERSION}|{record.id}|{request.url}"
    return f'"{hashlib.sha256(key.encode()).hexdigest()[:32]}"'


def tag_matches(if_none_match: str | None, etag: str) -> bool:
    """Weak comparison of ``If-None-Match`` with the current ETag (RFC 9110, section 13.1.2).

    Args:
        if_none_match: The request header, or None.
        etag: The current entity tag.

    Returns:
        True when the header is ``*`` or lists the tag (with or without ``W/``).
    """
    if if_none_match is None:
        return False
    tags = {tag.strip().removeprefix("W/") for tag in if_none_match.split(",")}
    return "*" in tags or etag in tags


def cached_response(request: Request, record: ForecastRecord, media_type: str,
                    build: Callable[[], bytes]) -> Response:
    """Answer a GET of a stored forecast with long-lived cache headers, or 304 when the client copy is current.

    Args:
        request: The incoming request (URL and ``If-None-Match``).
        record: The forecast it reads.
        media_type: Media type of the body.
        build: Builds the body; not called for a 304.

    Returns:
        200 with the body, or 304 without it; both carry ``Cache-Control`` and ``ETag``.
    """
    etag = entity_tag(request, record)
    headers = {"Cache-Control": CACHE_IMMUTABLE, "ETag": etag}
    if tag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    return Response(content=build(), media_type=media_type, headers=headers)


def forecast_links(request: Request, record: ForecastRecord) -> ForecastLinks:
    """Absolute URLs of a forecast and of its products, built from the base URL of the request.

    Args:
        request: The incoming request.
        record: The forecast.

    Returns:
        The links; ``point`` and ``recommendations`` are templates with ``{lat}``, ``{lon}`` and ``{activity}``.
    """
    forecast_id = str(record.id)
    maps = [
        MapLinks(valid_time=t, **{
            variable.value: str(request.url_for("forecast_map", forecast_id=forecast_id, variable=variable.value)
                                .include_query_params(valid_time=iso(naive_utc(t))))
            for variable in MapVariable
        })
        for t in record.target_times
    ]
    return ForecastLinks(
        self=str(request.url_for("read_forecast", forecast_id=forecast_id)), maps=maps,
        point=f"{request.url_for('forecast_point', forecast_id=forecast_id)}?lat={{lat}}&lon={{lon}}",
        alerts=str(request.url_for("forecast_alerts", forecast_id=forecast_id)),
        recommendations=(f"{request.url_for('forecast_recommendations', forecast_id=forecast_id)}"
                         "?activity={activity}&lat={lat}&lon={lon}"),
        activities=str(request.url_for("list_activities")),
    )


def describe(forecaster: Forecaster) -> ModelDescription:
    """Validate the model card of the forecaster.

    Args:
        forecaster: The loaded model.

    Returns:
        The typed model card.
    """
    return ModelDescription.model_validate(forecaster.model_card())


def wrf_grid_spec(grid: StaticGrid) -> WrfGridSpec:
    """Describe the WRF output grid.

    Args:
        grid: The static grid.

    Returns:
        Shape, orientation and coordinates of the grid.
    """
    return WrfGridSpec(rows=WRF_ROWS, cols=WRF_COLS, lats=np.round(grid.wrf_lats.astype(float), 5).tolist(),
                       lons=np.round(grid.wrf_lons.astype(float), 5).tolist())


def variable_specs(with_ranges: bool) -> list[VariableSpec]:
    """Describe the four variables.

    Args:
        with_ranges: Whether to include the accepted input ranges.

    Returns:
        One entry per variable, in model order.
    """
    return [VariableSpec(name=name, unit=UNITS[name], description=DESCRIPTIONS[name],
                         valid_range=INPUT_RANGES[name] if with_ranges else None) for name in VARIABLES]


def check_health(forecaster: Forecaster | None, repository: ForecastRepository | None) -> HealthResponse:
    """Report whether the model is loaded and the database answers.

    Args:
        forecaster: The loaded model, or None.
        repository: The storage, or None.

    Returns:
        The health body; status is ``degraded`` when either part is missing.
    """
    database_ok = repository is not None and repository.ping()
    return HealthResponse(status="ok" if forecaster is not None and database_ok else "degraded",
                          model_loaded=forecaster is not None, database="ok" if database_ok else "unavailable")


def describe_model(forecaster: Forecaster) -> ModelCardResponse:
    """Build the model card: ensemble members, input specification and output specification.

    Args:
        forecaster: The loaded model.

    Returns:
        The model card body.
    """
    card, grid = describe(forecaster), forecaster.grid
    needs = card.input_requirements
    gfs_grid = GfsGridSpec(rows=GFS_ROWS, cols=GFS_COLS, lats=grid.gfs_lats.astype(float).tolist(),
                           lons=grid.gfs_lons.astype(float).tolist())
    model_input = InputSpec(grid=gfs_grid, variables=variable_specs(with_ranges=True), frames=FRAMES_LAYOUT,
                            max_frames=MAX_FRAMES, target_hours_utc=needs.target_hours_utc,
                            context_hours_before=needs.context_hours_before,
                            context_hours_after=needs.context_hours_after, needs_full_utc_day=needs.needs_full_utc_day,
                            context_00_utc=needs.context_00_utc, recommended_window=RECOMMENDED_WINDOW)
    output = OutputSpec(grid=wrf_grid_spec(grid), variables=variable_specs(with_ranges=False),
                        elevation_range_m=(round(float(grid.dem.min()), 1), round(float(grid.dem.max()), 1)))
    return ModelCardResponse(name=card.name, version=card.version, description=card.description,
                             kaggle_public_score=card.kaggle_public_score, recipe=card.recipe, members=card.members,
                             modes=card.modes, input=model_input, output=output)


def build_series(gfs: GfsInput) -> GfsSeries:
    """Turn the GFS frames of a request into the series the model runtime reads.

    Args:
        gfs: The validated GFS input.

    Returns:
        The series: consecutive hourly times and a (n, 17, 13, 4) float32 cube (channels rh, t, u, v).
    """
    channels = np.asarray([[getattr(frame, name) for name in VARIABLES] for frame in gfs.frames], dtype=np.float32)
    times = pd.date_range(naive_utc(gfs.start_time), periods=len(gfs.frames), freq="h")
    return GfsSeries(times=times, cube=np.ascontiguousarray(channels.transpose(0, 2, 3, 1)))


def target_context(target: pd.Timestamp, needs: InputRequirements) -> ContextRequirement:
    """Context rule of one target: 00 UTC targets have their own (the 00 UTC map), the other hours share one.

    Args:
        target: Target valid time (naive UTC).
        needs: Context requirements of the model.

    Returns:
        The context requirement that applies to the target.
    """
    return needs.context_00_utc if target.hour == 0 else needs


def context_span(target: pd.Timestamp, needs: InputRequirements) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last GFS hours a target uses.

    Args:
        target: Target valid time (naive UTC).
        needs: Context requirements of the model.

    Returns:
        The first and last hour of the context of the target.
    """
    context = target_context(target, needs)
    first = target - context.context_hours_before * ONE_HOUR
    last = target + context.context_hours_after * ONE_HOUR
    if context.needs_full_utc_day:
        day = target.normalize()
        first, last = min(first, day), max(last, day + 23 * ONE_HOUR)
    return first, last


def context_warning(target: pd.Timestamp, window: tuple[pd.Timestamp, pd.Timestamp],
                    needs: InputRequirements) -> str | None:
    """Explain which context hours of a target are outside the input window.

    Args:
        target: Target valid time (naive UTC).
        window: First and last hour of the input window.
        needs: Context requirements of the model.

    Returns:
        A warning, or None when the context is complete.
    """
    first, last = context_span(target, needs)
    before = max(int((window[0] - first) / ONE_HOUR), 0)
    after = max(int((last - window[1]) / ONE_HOUR), 0)
    if before == after == 0:
        return None
    return (f"{iso(target)}: {before + after} context hour(s) outside the input window (the target uses "
            f"{iso(first)} to {iso(last)}); the nearest available hours were used instead, as in training, so the "
            f"forecast may be less accurate.")


def context_rule(context: ContextRequirement) -> str:
    """Describe a context requirement for error messages.

    Args:
        context: The requirement.

    Returns:
        Text such as ``frames from 12 h before to 12 h after the target and its whole UTC day``.
    """
    day = " and its whole UTC day" if context.needs_full_utc_day else ""
    return (f"frames from {context.context_hours_before} h before to {context.context_hours_after} h after the "
            f"target{day}")


def select_targets(requested: list[datetime] | None, window: tuple[pd.Timestamp, pd.Timestamp],
                   needs: InputRequirements) -> list[pd.Timestamp]:
    """Validate the requested target times or choose the default ones.

    Args:
        requested: Target times of the request (UTC, sorted, unique), or None for the default.
        window: First and last hour of the input window.
        needs: Context requirements of the model.

    Returns:
        The target valid times (naive UTC), increasing.

    Raises:
        HTTPException: 422 when a requested target is not a model hour or lies outside the window, or when no
            default target has its full context.
    """
    hours = set(needs.target_hours_utc)
    if requested is None:
        candidates = pd.date_range(window[0], window[1], freq="h")
        targets = [t for t in candidates if t.hour in hours and context_warning(t, window, needs) is None]
        if not targets:
            raise http_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "No target hour of the GFS window has its full context; send a longer window or list target_times",
                [f"03-21 UTC targets: {context_rule(needs)}", f"00 UTC targets: {context_rule(needs.context_00_utc)}",
                 RECOMMENDED_WINDOW],
            )
        return targets
    targets = [naive_utc(value) for value in requested]
    errors = [f"target_times[{i}] = {iso(t)}: UTC hour {t.hour:02d} is not predicted (use {sorted(hours)})"
              for i, t in enumerate(targets) if t.hour not in hours]
    errors += [f"target_times[{i}] = {iso(t)} is outside the GFS window {iso(window[0])} to {iso(window[1])}"
               for i, t in enumerate(targets) if not window[0] <= t <= window[1]]
    if errors:
        raise http_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid target_times", errors)
    return targets


def summarize(frame: np.ndarray) -> FieldSummary:
    """Minimum, mean and maximum of every variable over the full grid.

    Args:
        frame: Maps of one hour, shape (4, 70, 35).

    Returns:
        The per-variable summary.
    """
    stats = {name: ValueSummary(min=round(float(channel.min()), DECIMALS), mean=round(float(channel.mean()), DECIMALS),
                                max=round(float(channel.max()), DECIMALS))
             for name, channel in zip(VARIABLES, frame.astype(np.float64), strict=True)}
    return FieldSummary(**stats)


def forecast_frame(valid_time: datetime, frame: np.ndarray, grid: StaticGrid,
                   cells: list[tuple[int, int]] | None) -> ForecastFrame:
    """Build the body of one predicted hour.

    Args:
        valid_time: Valid time (UTC).
        frame: Maps of that hour, shape (4, 70, 35).
        grid: The static grid.
        cells: (row, col) pixels to return, or None for the full grid.

    Returns:
        The frame with its summary and either the full maps or the requested cells.
    """
    values = frame.astype(np.float64).round(DECIMALS)
    if cells is None:
        return ForecastFrame(valid_time=valid_time, summary=summarize(frame),
                             grid=GridFields(**{name: channel.tolist() for name, channel in zip(VARIABLES, values,
                                                                                                strict=True)}))
    picked = []
    for row, col in cells:
        pixel = pixel_at(grid, row, col)
        picked.append(CellForecast(row=row, col=col, lat=round(pixel.lat, 5), lon=round(pixel.lon, 5),
                                   elevation_m=round(pixel.elevation_m, 1),
                                   **{name: float(values[k, row, col]) for k, name in enumerate(VARIABLES)}))
    return ForecastFrame(valid_time=valid_time, summary=summarize(frame), cells=picked)


def forecast_response(request: Request, record: ForecastRecord, forecaster: Forecaster,
                      cells: list[tuple[int, int]] | None) -> ForecastResponse:
    """Build the body of a forecast (shared by the POST and the GET).

    Args:
        request: The incoming request (base URL of the links).
        record: The forecast.
        forecaster: The loaded model (grid and context requirements).
        cells: (row, col) pixels to return, or None for the full grid.

    Returns:
        The forecast body, with the context warnings of its targets and the links to its products. ``mode`` is set
        only for fast forecasts, so a full forecast has the same body as before the mode existed.
    """
    start = naive_utc(record.input_start)
    window = (start, start + (record.input_hours - 1) * ONE_HOUR)
    needs = describe(forecaster).input_requirements
    warnings = [w for t in record.target_times if (w := context_warning(naive_utc(t), window, needs)) is not None]
    frames = [forecast_frame(t, frame, forecaster.grid, cells)
              for t, frame in zip(record.target_times, record.fields, strict=True)]
    return ForecastResponse(
        forecast_id=record.id, created_at=record.created_at,
        model=ModelRef(name=record.model_name, version=record.model_version),
        client_reference=record.client_reference, mode=None if record.mode is DEFAULT_MODE else record.mode,
        input=InputWindow(start_time=aware_utc(window[0]), end_time=aware_utc(window[1]), hours=record.input_hours),
        latency_ms=record.latency_ms, grid=wrf_grid_spec(forecaster.grid) if cells is None else None,
        warnings=warnings, forecasts=frames, links=forecast_links(request, record),
    )


def store(repository: ForecastRepository, record: ForecastRecord) -> None:
    """Save a forecast, mapping storage failures to 503.

    Args:
        repository: The storage.
        record: The forecast.

    Raises:
        HTTPException: 503 when the database is unavailable.
    """
    try:
        repository.save(record)
    except StorageUnavailableError as error:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, "The forecast was computed but could not be stored; "
                                                              "the database is unavailable") from error


def load(repository: ForecastRepository, forecast_id: UUID) -> ForecastRecord:
    """Read a forecast, mapping missing ids to 404 and storage failures to 503.

    Args:
        repository: The storage.
        forecast_id: The forecast identifier.

    Returns:
        The forecast.

    Raises:
        HTTPException: 404 when it does not exist, 503 when the database is unavailable.
    """
    try:
        record = repository.get(forecast_id)
    except StorageUnavailableError as error:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, "The database is unavailable") from error
    if record is None:
        raise http_error(status.HTTP_404_NOT_FOUND, f"Forecast {forecast_id} not found")
    return record


def create_forecast(request: Request, body: ForecastRequest, forecaster: Forecaster,
                    repository: ForecastRepository) -> Response:
    """Run the model on the GFS frames of a request (in its ``mode``), store the result and return it.

    Args:
        request: The incoming request (base URL of the links).
        body: The validated request body.
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        201 with the forecast body (full grid, or the requested cells), the ``Location`` of the stored forecast and
        ``Cache-Control: no-store``.

    Raises:
        HTTPException: 422 for invalid targets, 503 when the database is unavailable.
    """
    card = describe(forecaster)
    series = build_series(body.gfs)
    window = (series.times[0], series.times[-1])
    targets = select_targets(body.target_times, window, card.input_requirements)
    started = time.perf_counter()
    fields = np.asarray(forecaster.predict(series, targets, mode=body.mode), dtype=np.float32)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    record = ForecastRecord(
        id=uuid4(), created_at=datetime.now(UTC), model_name=card.name, model_version=card.version,
        client_reference=body.client_reference, input_start=aware_utc(window[0]), input_hours=len(series),
        target_times=[aware_utc(t) for t in targets], latency_ms=latency_ms, fields=fields, mode=body.mode,
    )
    store(repository, record)
    cells = None if body.cells is None else [(cell.row, cell.col) for cell in body.cells]
    content = json_bytes(forecast_response(request, record, forecaster, cells), exclude_none=True)
    return Response(content=content, status_code=status.HTTP_201_CREATED, media_type=JSON_MEDIA_TYPE,
                    headers={"Location": f"/v1/forecasts/{record.id}", "Cache-Control": CACHE_NO_STORE})


def parse_cells(text: str | None) -> list[tuple[int, int]] | None:
    """Parse the ``cells`` query parameter, e.g. ``10:5,20:7``.

    Args:
        text: Comma-separated ``row:col`` pairs, or None for the full grid.

    Returns:
        Sorted unique (row, col) pairs, or None.

    Raises:
        HTTPException: 422 when a pair is malformed or outside the grid.
    """
    if text is None:
        return None
    cells, errors = set(), []
    for item in text.split(","):
        row, sep, col = item.strip().partition(":")
        if not (sep and row.isdigit() and col.isdigit()):
            errors.append(f"{item!r} is not a row:col pair")
        elif int(row) >= WRF_ROWS or int(col) >= WRF_COLS:
            errors.append(f"{item!r} is outside the grid (rows 0-{WRF_ROWS - 1}, columns 0-{WRF_COLS - 1})")
        else:
            cells.add((int(row), int(col)))
    if errors:
        raise http_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid cells", errors)
    return sorted(cells)


def read_forecast(request: Request, forecast_id: UUID, cells: str | None, forecaster: Forecaster,
                  repository: ForecastRepository) -> Response:
    """Return a stored forecast.

    Args:
        request: The incoming request (base URL of the links, ``If-None-Match``).
        forecast_id: The forecast identifier.
        cells: Optional ``row:col`` list (see ``parse_cells``).
        forecaster: The loaded model (grid and context requirements).
        repository: The storage.

    Returns:
        The forecast body, as returned when it was created, with cache headers (or 304).

    Raises:
        HTTPException: 422 for invalid cells, 404 for an unknown id, 503 when the database is unavailable.
    """
    selected = parse_cells(cells)
    record = load(repository, forecast_id)
    return cached_response(request, record, JSON_MEDIA_TYPE, lambda: json_bytes(
        forecast_response(request, record, forecaster, selected), exclude_none=True))


def delete_forecast(forecast_id: UUID, repository: ForecastRepository) -> Response:
    """Remove a stored forecast and its maps.

    Args:
        forecast_id: The forecast identifier.
        repository: The storage.

    Returns:
        An empty 204 response.

    Raises:
        HTTPException: 404 for an unknown id, 503 when the database is unavailable.
    """
    try:
        deleted = repository.delete(forecast_id)
    except StorageUnavailableError as error:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, "The database is unavailable") from error
    if not deleted:
        raise http_error(status.HTTP_404_NOT_FOUND, f"Forecast {forecast_id} not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def frame_index(record: ForecastRecord, valid_time: datetime | None) -> int:
    """Position of a valid time in a forecast.

    Args:
        record: The forecast.
        valid_time: The wanted valid time, or None for the first one.

    Returns:
        The index into ``record.fields``.

    Raises:
        HTTPException: 422 when the forecast does not contain that time.
    """
    if valid_time is None:
        return 0
    wanted = to_utc(valid_time)
    if wanted not in record.target_times:
        raise http_error(status.HTTP_422_UNPROCESSABLE_CONTENT, f"The forecast has no valid_time {wanted.isoformat()}",
                         [f"Available: {', '.join(t.isoformat() for t in record.target_times)}"])
    return record.target_times.index(wanted)


def render_forecast_map(request: Request, forecast_id: UUID, variable: MapVariable, valid_time: datetime | None,
                        forecaster: Forecaster, repository: ForecastRepository) -> Response:
    """Draw one predicted hour of a stored forecast as a PNG map.

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        variable: ``rh``, ``t`` or ``wind``.
        valid_time: The valid time to draw, or None for the first one.
        forecaster: The loaded model (grid).
        repository: The storage.

    Returns:
        The PNG image with cache headers (or 304, without drawing it).

    Raises:
        HTTPException: 422 for an unknown valid time, 404 for an unknown id, 503 when the database is unavailable.
    """
    record = load(repository, forecast_id)
    index = frame_index(record, valid_time)
    title = (f"{record.model_name} {record.model_version}\n"
             f"valid {record.target_times[index]:%Y-%m-%d %H:%M} UTC")
    return cached_response(request, record, PNG_MEDIA_TYPE,
                           lambda: render_map(record.fields[index], forecaster.grid, variable.value, title))


def point_location(lat: float, lon: float, pixel: Pixel) -> PointLocation:
    """Describe the pixel used for a site.

    Args:
        lat: Requested latitude (degrees).
        lon: Requested longitude (degrees).
        pixel: The nearest pixel.

    Returns:
        The requested and used coordinates, the elevation and the distance between them.
    """
    return PointLocation(
        requested_lat=lat, requested_lon=lon, row=pixel.row, col=pixel.col, lat=round(pixel.lat, 5),
        lon=round(pixel.lon, 5), elevation_m=round(pixel.elevation_m, 1),
        distance_km=round(distance_km(lat, lon, pixel.lat, pixel.lon), 3),
    )


def point_response(record: ForecastRecord, lat: float, lon: float, pixel: Pixel) -> PointResponse:
    """Build the site time series of a forecast.

    Args:
        record: The forecast.
        lat: Requested latitude (degrees).
        lon: Requested longitude (degrees).
        pixel: The nearest pixel.

    Returns:
        The pixel used and its weather at every valid time.
    """
    series = [
        PointConditions(valid_time=t, t_k=round(c.t_k, 2), t_c=round(c.t_c, 2), rh=round(c.rh, 1),
                        dew_point_c=round(c.dew_point_c, 2), wind_speed_ms=round(c.wind_speed_ms, 2),
                        wind_direction_deg=round(c.wind_direction_deg, 1), u=round(c.u, 2), v=round(c.v, 2))
        for t, c in zip(record.target_times, site_conditions(record.fields, pixel.row, pixel.col), strict=True)
    ]
    return PointResponse(forecast_id=record.id, model=ModelRef(name=record.model_name, version=record.model_version),
                         location=point_location(lat, lon, pixel), series=series)


def forecast_point(request: Request, forecast_id: UUID, lat: float, lon: float, forecaster: Forecaster,
                   repository: ForecastRepository) -> Response:
    """Time series of site weather at the WRF pixel nearest to a coordinate.

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        lat: Latitude of the site (degrees), inside the domain (checked by the request schema).
        lon: Longitude of the site (degrees), inside the domain (checked by the request schema).
        forecaster: The loaded model (grid).
        repository: The storage.

    Returns:
        The pixel used and its weather at every valid time of the forecast, with cache headers (or 304).

    Raises:
        HTTPException: 404 for an unknown id, 503 when the database is unavailable.
    """
    pixel = nearest_pixel(forecaster.grid, lat, lon)
    record = load(repository, forecast_id)
    return cached_response(request, record, JSON_MEDIA_TYPE,
                           lambda: json_bytes(point_response(record, lat, lon, pixel)))


def hazard_summary(hazard: Hazard, unit: str) -> HazardSummary:
    """Convert a hazard measured by ``core.products`` into its response body.

    Args:
        hazard: The measured hazard.
        unit: Unit of the worst value.

    Returns:
        The hazard body.
    """
    worst = None
    if hazard.worst is not None and hazard.worst_value is not None:
        pixel = hazard.worst
        worst = WorstPixel(row=pixel.row, col=pixel.col, lat=round(pixel.lat, 5), lon=round(pixel.lon, 5),
                           elevation_m=round(pixel.elevation_m, 1), value=round(hazard.worst_value, 2), unit=unit)
    return HazardSummary(pixels=hazard.pixels, area_pct=round(hazard.area_pct, 2), worst=worst)


def alerts_response(record: ForecastRecord, query: AlertQuery, grid: StaticGrid, considered: int) -> AlertsResponse:
    """Build the area alerts of a forecast.

    Args:
        record: The forecast.
        query: The hazard thresholds and the optional elevation limit.
        grid: The static grid.
        considered: Number of pixels at or below the elevation limit (at least one, since the request schema keeps
            the limit at or above the lowest pixel).

    Returns:
        Per valid time: affected area, pixel count and worst pixel of each hazard, and an alert level.
    """
    thresholds = AlertThresholds(frost_c=query.frost_c, wind_ms=query.wind_ms, dry_rh=query.dry_rh,
                                 max_elevation_m=query.max_elevation_m)
    frames = []
    for valid_time, fields in zip(record.target_times, record.fields, strict=True):
        alerts = hour_alerts(fields, grid, thresholds)
        frames.append(AlertFrame(valid_time=valid_time, level=alerts.level, frost=hazard_summary(alerts.frost, "°C"),
                                 strong_wind=hazard_summary(alerts.strong_wind, "m/s"),
                                 dry_air=hazard_summary(alerts.dry_air, "%")))
    return AlertsResponse(
        forecast_id=record.id, model=ModelRef(name=record.model_name, version=record.model_version),
        thresholds=query, pixels_considered=considered, rules=ALERT_RULES,
        overall_level=highest_level([frame.level for frame in frames]), times=frames,
    )


def forecast_alerts(request: Request, forecast_id: UUID, query: AlertQuery, forecaster: Forecaster,
                    repository: ForecastRepository) -> Response:
    """Frost, strong-wind and dry-air alerts over the domain for every valid time of a forecast.

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        query: The hazard thresholds and the optional elevation limit.
        forecaster: The loaded model (grid).
        repository: The storage.

    Returns:
        The alerts body with cache headers (or 304).

    Raises:
        HTTPException: 404 for an unknown id, 503 when the database is unavailable.
    """
    record = load(repository, forecast_id)
    grid = forecaster.grid
    considered = int(considered_mask(grid, query.max_elevation_m).sum())
    return cached_response(request, record, JSON_MEDIA_TYPE,
                           lambda: json_bytes(alerts_response(record, query, grid, considered)))


def activity_hour(slot: Slot) -> ActivityHour:
    """Convert a judged hour into its response body.

    Args:
        slot: The judged hour.

    Returns:
        The hour with its score, status, values and reasons.
    """
    values = {variable.value: value for variable, value in slot.conditions.items()}
    conditions = SiteValues(t_c=round(values["t_c"], 2), rh=round(values["rh"], 1),
                            wind_speed_ms=round(values["wind_speed_ms"], 2),
                            wind_chill_c=round(values["wind_chill_c"], 2))
    return ActivityHour(valid_time=slot.valid_time, local_time=slot.local_time, score=round(slot.score, 3),
                        status=slot.status, conditions=conditions, reasons=[check.text for check in slot.checks])


def recommendations_response(record: ForecastRecord, activity: Activity, lat: float, lon: float,
                             pixel: Pixel) -> RecommendationsResponse:
    """Judge every valid time of a forecast at a site for an activity.

    Args:
        record: The forecast.
        activity: The activity to plan.
        lat: Requested latitude (degrees).
        lon: Requested longitude (degrees).
        pixel: The pixel nearest to the site.

    Returns:
        The judged hours, best windows, hours to avoid and a summary.
    """
    result = recommend(activity, record.target_times, site_conditions(record.fields, pixel.row, pixel.col))
    windows = [ActivityWindow(start=w.slots[0].valid_time, end=w.slots[-1].valid_time,
                              start_local=w.slots[0].local_time, end_local=w.slots[-1].local_time,
                              slots=len(w.slots), quality=w.quality, score=round(w.score, 3))
               for w in result.windows]
    avoid = [AvoidHour(valid_time=slot.valid_time, local_time=slot.local_time,
                       reasons=[check.text for check in slot.failures])
             for slot in result.avoid]
    act_before = result.act_before
    return RecommendationsResponse(
        forecast_id=record.id, model=ModelRef(name=record.model_name, version=record.model_version),
        activity=ActivityRef(id=result.profile.activity, name=result.profile.name), method=METHOD,
        location=point_location(lat, lon, pixel), summary=result.summary,
        act_before=None if act_before is None else act_before.valid_time,
        act_before_local=None if act_before is None else act_before.local_time,
        best_windows=windows, avoid=avoid, times=[activity_hour(slot) for slot in result.slots],
    )


def forecast_recommendations(request: Request, forecast_id: UUID, activity: Activity, lat: float, lon: float,
                             forecaster: Forecaster, repository: ForecastRepository) -> Response:
    """Rule-based planning of an activity at a site from a stored forecast (heuristics, not a trained model).

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        activity: The activity to plan.
        lat: Latitude of the site (degrees), inside the domain (checked by the request schema).
        lon: Longitude of the site (degrees), inside the domain (checked by the request schema).
        forecaster: The loaded model (grid).
        repository: The storage.

    Returns:
        The recommendations body with cache headers (or 304).

    Raises:
        HTTPException: 404 for an unknown id, 503 when the database is unavailable.
    """
    pixel = nearest_pixel(forecaster.grid, lat, lon)
    record = load(repository, forecast_id)
    return cached_response(request, record, JSON_MEDIA_TYPE,
                           lambda: json_bytes(recommendations_response(record, activity, lat, lon, pixel)))


def activity_spec(profile: ActivityProfile) -> ActivitySpec:
    """Describe an activity profile for the catalogue.

    Args:
        profile: The profile.

    Returns:
        Its identifier, audience, purpose and rules.
    """
    rules = [RuleSpec(variable=rule.variable, unit=VARIABLE_UNITS[rule.variable], label=rule.label,
                      ideal_min=rule.ideal[0], ideal_max=rule.ideal[1], tolerated_min=rule.tolerated[0],
                      tolerated_max=rule.tolerated[1]) for rule in profile.rules]
    return ActivitySpec(id=profile.activity, name=profile.name, for_whom=profile.for_whom,
                        looks_for=profile.looks_for, rules=rules)


def list_activities() -> ActivitiesResponse:
    """The catalogue of activities accepted by the recommendations endpoint.

    Returns:
        The scoring method and every activity with its rules.
    """
    return ActivitiesResponse(method=METHOD, activities=[activity_spec(profile) for profile in ACTIVITIES.values()])


def frost_site(grid: StaticGrid, lat: float | None, lon: float | None) -> tuple[float, float, Pixel] | None:
    """Pick the pixel of the optional site of a frost request.

    Args:
        grid: The static grid.
        lat: Latitude of the site (degrees), or None.
        lon: Longitude of the site (degrees), or None.

    Returns:
        The requested latitude and longitude with their nearest pixel, or None when neither coordinate is sent.

    Raises:
        HTTPException: 422 when only one of the two coordinates is sent.
    """
    if lat is None and lon is None:
        return None
    if lat is None or lon is None:
        missing = "lat" if lat is None else "lon"
        raise http_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "lat and lon must be sent together",
                         [f"query.{missing}: Field required when {'lon' if missing == 'lat' else 'lat'} is sent"])
    return lat, lon, nearest_pixel(grid, lat, lon)


def frost_frame(valid_time: datetime, t_k: np.ndarray, threshold_c: float, sigma_k: float, grid: StaticGrid,
                site: Pixel | None, cells: list[tuple[int, int]] | None) -> FrostFrame:
    """Build the frost probability body of one valid time.

    Args:
        valid_time: Valid time (UTC).
        t_k: Predicted temperature of that hour in kelvin, shape (70, 35).
        threshold_c: Frost threshold in °C.
        sigma_k: Standard deviation of the temperature error, in K.
        grid: The static grid.
        site: Pixel of the requested site, or None.
        cells: (row, col) pixels to return, or None.

    Returns:
        The frost share of the domain, the highest probability and, when asked, the site and the cells.
    """
    t_c = t_k.astype(np.float64) - KELVIN
    probability = frost_probability(t_k, threshold_c, sigma_k)
    summary = hour_frost(probability, t_c, grid)
    worst = summary.max_pixel
    point = None if site is None else FrostValue(t_c=round(float(t_c[site.row, site.col]), 2),
                                                 p=round(float(probability[site.row, site.col]), DECIMALS))
    picked = None
    if cells is not None:
        picked = []
        for row, col in cells:
            pixel = pixel_at(grid, row, col)
            picked.append(FrostCell(row=row, col=col, lat=round(pixel.lat, 5), lon=round(pixel.lon, 5),
                                    elevation_m=round(pixel.elevation_m, 1), t_c=round(float(t_c[row, col]), 2),
                                    p=round(float(probability[row, col]), DECIMALS)))
    return FrostFrame(
        valid_time=valid_time, pixels=summary.pixels, area_pct=round(summary.area_pct, 2),
        expected_area_pct=round(summary.expected_area_pct, 2), max_p=round(summary.max_p, DECIMALS),
        max_pixel=FrostPixel(row=worst.row, col=worst.col, lat=round(worst.lat, 5), lon=round(worst.lon, 5),
                             elevation_m=round(worst.elevation_m, 1), t_c=round(summary.max_pixel_t_c, 2)),
        point=point, cells=picked,
    )


def frost_response(record: ForecastRecord, threshold_c: float, calibration: FrostCalibration, grid: StaticGrid,
                   site: tuple[float, float, Pixel] | None, cells: list[tuple[int, int]] | None) -> FrostResponse:
    """Build the frost probability of every valid time of a forecast.

    Args:
        record: The forecast.
        threshold_c: Frost threshold in °C.
        calibration: The sigma of the temperature error.
        grid: The static grid.
        site: Requested latitude, longitude and nearest pixel, or None.
        cells: (row, col) pixels to return, or None.

    Returns:
        The frost body.
    """
    pixel = None if site is None else site[2]
    frames = [frost_frame(t, fields[T], threshold_c, calibration.sigma_k, grid, pixel, cells)
              for t, fields in zip(record.target_times, record.fields, strict=True)]
    info = FrostCalibrationInfo(sigma_k=calibration.sigma_k, calibrated_thresholds_c=list(calibration.thresholds_c),
                                fitted_on=calibration.fitted_on, checked_on=calibration.checked_on)
    return FrostResponse(
        forecast_id=record.id, model=ModelRef(name=record.model_name, version=record.model_version),
        threshold_c=threshold_c, decision_p=FROST_DECISION_P, method=calibration.method(), calibration=info,
        location=None if site is None else point_location(*site), times=frames,
    )


def forecast_frost(request: Request, forecast_id: UUID, threshold_c: float, cells: str | None, lat: float | None,
                   lon: float | None, forecaster: Forecaster, repository: ForecastRepository) -> Response:
    """Frost probability of every valid time of a stored forecast, computed at read time from its T maps.

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        threshold_c: Frost threshold in °C (bounds checked by the request schema).
        cells: Optional ``row:col`` list (see ``parse_cells``).
        lat: Optional site latitude (degrees), sent with ``lon``.
        lon: Optional site longitude (degrees), sent with ``lat``.
        forecaster: The loaded model (grid and frost calibration).
        repository: The storage.

    Returns:
        The frost body with cache headers (or 304).

    Raises:
        HTTPException: 422 for invalid cells or a lone coordinate, 404 for an unknown id, 503 when the database is
            unavailable.
    """
    selected = parse_cells(cells)
    site = frost_site(forecaster.grid, lat, lon)
    record = load(repository, forecast_id)
    return cached_response(request, record, JSON_MEDIA_TYPE, lambda: json_bytes(
        frost_response(record, threshold_c, forecaster.frost, forecaster.grid, site, selected), exclude_none=True))


def render_frost_map(request: Request, forecast_id: UUID, valid_time: datetime | None, threshold_c: float,
                     forecaster: Forecaster, repository: ForecastRepository) -> Response:
    """Draw the frost probability of one hour of a stored forecast as a PNG map.

    Args:
        request: The incoming request (``If-None-Match``).
        forecast_id: The forecast identifier.
        valid_time: The valid time to draw, or None for the first one.
        threshold_c: Frost threshold in °C.
        forecaster: The loaded model (grid and frost calibration).
        repository: The storage.

    Returns:
        The PNG image with cache headers (or 304, without drawing it).

    Raises:
        HTTPException: 422 for an unknown valid time, 404 for an unknown id, 503 when the database is unavailable.
    """
    record = load(repository, forecast_id)
    index = frame_index(record, valid_time)
    title = (f"{record.model_name} {record.model_version}\n"
             f"P(T < {threshold_c:g} °C), sigma {forecaster.frost.sigma_k:g} K\n"
             f"valid {record.target_times[index]:%Y-%m-%d %H:%M} UTC")

    def draw() -> bytes:
        """Compute the probability map of the hour and render it.

        Returns:
            The PNG image bytes.
        """
        probability = frost_probability(record.fields[index][T], threshold_c, forecaster.frost.sigma_k)
        return render_probability_map(probability, forecaster.grid, threshold_c, FROST_DECISION_P, title)

    return cached_response(request, record, PNG_MEDIA_TYPE, draw)


def live_snapshot(provider: LiveGfsProvider) -> LiveGfs:
    """Read the current GFS download, mapping "nothing downloaded yet" to 503.

    Args:
        provider: The cached Open-Meteo download.

    Returns:
        The download (possibly stale).

    Raises:
        HTTPException: 503 when there is no download yet.
    """
    try:
        return provider.get()
    except LiveGfsUnavailableError as error:
        raise http_error(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error


def stale_warning(snapshot: LiveGfs) -> str | None:
    """Explain why a download is older than the refresh age.

    Args:
        snapshot: The download.

    Returns:
        A Spanish warning, or None when the download is fresh.
    """
    if not snapshot.stale:
        return None
    reason = f" ({snapshot.error})" if snapshot.error else ""
    return (f"No se pudo actualizar el GFS de Open-Meteo{reason}; se usa la última descarga, del "
            f"{snapshot.fetched_at.strftime('%Y-%m-%d %H:%M')} UTC.")


def latest_gfs(provider: LiveGfsProvider) -> Response:
    """Serve the cached GFS forecast in the model's input layout (base64 float32), with its available days.

    Args:
        provider: The cached Open-Meteo download.

    Returns:
        The download body; ``Cache-Control: no-cache`` because it changes with every GFS run.

    Raises:
        HTTPException: 503 when there is no download yet.
    """
    snapshot = live_snapshot(provider)
    days = sorted(snapshot.windows())
    cube = np.ascontiguousarray(snapshot.cube, dtype="<f4")
    body = LiveGfsResponse(
        source=LIVE_SOURCE, fetched_at=snapshot.fetched_at, stale=snapshot.stale, warning=stale_warning(snapshot),
        start_time=aware_utc(snapshot.times[0]), end_time=aware_utc(snapshot.times[-1]), hours=len(snapshot.times),
        shape=list(cube.shape), variables=list(VARIABLES), layout="float32 little-endian, C order (hour, row, col, "
        "variable); row 0 = north (lat -7.25), column 0 = west (lon -79.0)", days=days,
        default_day=default_day(days), data=base64.b64encode(cube.tobytes()).decode("ascii"),
    )
    return Response(content=json_bytes(body), media_type=JSON_MEDIA_TYPE, headers={"Cache-Control": "no-cache"})


def create_live_forecast(request: Request, body: LiveForecastRequest, provider: LiveGfsProvider,
                         forecaster: Forecaster, repository: ForecastRepository) -> Response:
    """Forecast a day from the current GFS: cut its 49-hour window from the download and run ``create_forecast``.

    Args:
        request: The incoming request.
        body: The day and the options of ``POST /v1/forecasts``.
        provider: The cached Open-Meteo download.
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The same 201 response as ``POST /v1/forecasts``; a stale download adds the header ``X-GFS-Warning``.

    Raises:
        HTTPException: 422 when the day has no full window in the download, 503 when there is no download.
    """
    snapshot = live_snapshot(provider)
    days = sorted(snapshot.windows())
    day = body.day or default_day(days)
    if day is None or day not in days:
        raise http_error(status.HTTP_422_UNPROCESSABLE_CONTENT,
                         f"The current GFS download has no full 49-hour window for day {day}",
                         [f"available days: {', '.join(str(d) for d in days) or 'none'}"])
    start, frames = snapshot.window(day)
    rounded = np.round(frames.astype(np.float64), 2)
    gfs = {"start_time": aware_utc(start),
           "frames": [{name: rounded[i, :, :, k].tolist() for k, name in enumerate(VARIABLES)}
                      for i in range(len(rounded))]}
    reference = body.client_reference or f"gfs-live {day} (descarga {snapshot.fetched_at:%Y-%m-%dT%H:%MZ})"
    forecast_request = ForecastRequest.model_validate({
        "gfs": gfs, "target_times": body.target_times, "cells": body.cells, "client_reference": reference,
        "mode": body.mode,
    })
    response = create_forecast(request, forecast_request, forecaster, repository)
    warning = stale_warning(snapshot)
    if warning:
        response.headers["X-GFS-Warning"] = warning.encode("ascii", "replace").decode("ascii")
    return response
