"""HTTP endpoints. Each one receives the parsed request, calls one function of ``service.handlers`` and returns."""

from typing import Annotated, Any

from fastapi import APIRouter, Body, Query, Request, Response, status

from service import handlers
from service.dependencies import ForecasterDep, LiveGfsDep, MaybeForecaster, MaybeRepository, RepositoryDep
from service.schemas import (
    FORECAST_REQUEST_EXAMPLES,
    ActivitiesResponse,
    ActivityQuery,
    AlertQuery,
    AlertsResponse,
    CellsQuery,
    ErrorResponse,
    ForecastId,
    ForecastRequest,
    ForecastResponse,
    FrostResponse,
    FrostThreshold,
    HealthResponse,
    LiveForecastRequest,
    LiveGfsResponse,
    Latitude,
    Longitude,
    MapVariablePath,
    ModelCardResponse,
    OptionalLatitude,
    OptionalLongitude,
    PointResponse,
    RecommendationsResponse,
    ValidTime,
)

router = APIRouter()
Responses = dict[int | str, dict[str, Any]]
NOT_FOUND: Responses = {404: {"model": ErrorResponse, "description": "Unknown forecast id"}}
UNAVAILABLE: Responses = {503: {"model": ErrorResponse,
                                "description": "Model not loaded, database not configured or database unavailable"}}
INVALID: Responses = {422: {"model": ErrorResponse,
                            "description": "Invalid request: the body lists every offending frame, field, target or "
                                           "parameter"}}
CACHE_HEADERS: dict[str, dict[str, Any]] = {
    "Cache-Control": {"description": "public, max-age=31536000, immutable: a stored forecast never changes",
                      "schema": {"type": "string"}},
    "ETag": {"description": "Entity tag; send it back in If-None-Match to get 304", "schema": {"type": "string"}},
}
CACHED: Responses = {
    200: {"headers": CACHE_HEADERS},
    304: {"description": "Not Modified: If-None-Match matches the ETag; no body", "headers": CACHE_HEADERS},
}
PNG: Responses = {**CACHED, 200: {"content": {"image/png": {}}, "description": "PNG map", "headers": CACHE_HEADERS}}
CREATED: Responses = {201: {"headers": {
    "Location": {"description": "Path of the stored forecast", "schema": {"type": "string"}},
    "Cache-Control": {"description": "no-store", "schema": {"type": "string"}},
}}}
CACHE_NOTE = (" Cacheable: the response carries Cache-Control immutable and an ETag, and a matching If-None-Match "
              "header returns 304.")
FROST_NOTE = ("Frost probability p = P(T < threshold_c) of every pixel, computed at read time from the stored "
              "temperature map: a Gaussian error of one calibrated sigma (fitted on the near validation cut, checked "
              "on the far one) around the v10b temperature.")
HEURISTIC_NOTE = ("Rule-based heuristics applied to the model forecast, not a trained model: transparent thresholds "
                  "on temperature, humidity, wind speed and wind chill.")


@router.get("/health", tags=["system"], summary="Service health",
            description="Whether the model is loaded and the database is reachable.")
def health(forecaster: MaybeForecaster, repository: MaybeRepository) -> HealthResponse:
    """Report the state of the service.

    Args:
        forecaster: The loaded model, or None.
        repository: The storage, or None.

    Returns:
        The health body.
    """
    return handlers.check_health(forecaster, repository)


@router.get("/v1/model", tags=["model"], summary="Model card and input/output specification",
            responses=UNAVAILABLE,
            description="The v10b ensemble (members and weights), the GFS input a client must send (grid, variables, "
                        "units, hours each target needs, recommended window) and the WRF output it receives.")
def model_card(forecaster: ForecasterDep) -> ModelCardResponse:
    """Describe the model.

    Args:
        forecaster: The loaded model.

    Returns:
        The model card body.
    """
    return handlers.describe_model(forecaster)


@router.post("/v1/forecasts", status_code=status.HTTP_201_CREATED, response_model=ForecastResponse,
             tags=["forecasts"], summary="Downscale GFS frames to WRF maps",
             responses={**CREATED, **INVALID, **UNAVAILABLE},
             description="Runs the model on consecutive hourly GFS frames, stores the predicted 70 x 35 maps and "
                         "returns them with absolute links to every product (links.maps[i].t is a PNG URL ready for "
                         "an <img> tag). Header Location points to the stored forecast; the response is no-store.")
def create_forecast(request: Request,
                    body: Annotated[ForecastRequest, Body(openapi_examples=FORECAST_REQUEST_EXAMPLES)],
                    forecaster: ForecasterDep, repository: RepositoryDep) -> Response:
    """Create a forecast.

    Args:
        request: The incoming request.
        body: The forecast request.
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The 201 response with the forecast body.
    """
    return handlers.create_forecast(request, body, forecaster, repository)


@router.get("/v1/gfs/latest", response_model=LiveGfsResponse, tags=["gfs"],
            summary="Current GFS forecast from Open-Meteo, in the model's input layout",
            responses={200: {"headers": {"Cache-Control": {"description": "no-cache", "schema": {"type": "string"}}}},
                       **UNAVAILABLE},
            description="The latest GFS 0.25° forecast of the 17 x 13 input grid, downloaded from Open-Meteo with the "
                        "official gfs_forecast.py and cached (refreshed every few hours; when Open-Meteo fails, the "
                        "previous download is served with stale=true). Lists the UTC days whose recommended 49-hour "
                        "window is complete. Use POST /v1/forecasts/live to forecast one of them.")
def latest_gfs(provider: LiveGfsDep) -> Response:
    """Serve the cached GFS download.

    Args:
        provider: The Open-Meteo GFS provider.

    Returns:
        The download body.
    """
    return handlers.latest_gfs(provider)


@router.post("/v1/forecasts/live", status_code=status.HTTP_201_CREATED, response_model=ForecastResponse,
             tags=["forecasts"], summary="Downscale today's GFS forecast (Open-Meteo) to WRF maps",
             responses={**CREATED, **INVALID, **UNAVAILABLE},
             description="Same as POST /v1/forecasts, but the GFS frames are the 49-hour window of `day` taken from "
                         "the current Open-Meteo forecast (GET /v1/gfs/latest). An empty body {} forecasts the night "
                         "that starts this evening in Lima. A stale download adds the header X-GFS-Warning.")
def create_live_forecast(request: Request, body: LiveForecastRequest, provider: LiveGfsDep,
                         forecaster: ForecasterDep, repository: RepositoryDep) -> Response:
    """Create a forecast from the current GFS.

    Args:
        request: The incoming request.
        body: The day and the forecast options.
        provider: The Open-Meteo GFS provider.
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The 201 response with the forecast body.
    """
    return handlers.create_live_forecast(request, body, provider, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}", response_model=ForecastResponse, tags=["forecasts"],
            summary="Read a stored forecast",
            responses={**CACHED, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description="The same body as the creation: full grid, or only the cells given as row:col pairs."
                        + CACHE_NOTE)
def read_forecast(request: Request, forecast_id: ForecastId, forecaster: ForecasterDep, repository: RepositoryDep,
                  cells: CellsQuery = None) -> Response:
    """Read a stored forecast.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        forecaster: The loaded model.
        repository: The storage.
        cells: Optional ``row:col`` pairs.

    Returns:
        The forecast body, or 304.
    """
    return handlers.read_forecast(request, forecast_id, cells, forecaster, repository)


@router.delete("/v1/forecasts/{forecast_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response,
               tags=["forecasts"], summary="Delete a stored forecast",
               responses={204: {"description": "Deleted; no body"}, **INVALID, **NOT_FOUND, **UNAVAILABLE},
               description="Removes the forecast and its maps. Copies already cached by clients or proxies are not "
                           "recalled; afterwards every endpoint of this id answers 404.")
def delete_forecast(forecast_id: ForecastId, repository: RepositoryDep) -> Response:
    """Delete a forecast.

    Args:
        forecast_id: The forecast identifier.
        repository: The storage.

    Returns:
        The empty 204 response.
    """
    return handlers.delete_forecast(forecast_id, repository)


@router.get("/v1/forecasts/{forecast_id}/maps/{variable}.png", response_class=Response, tags=["products"],
            summary="Predicted map as a PNG image", responses={**PNG, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description="Relative humidity, temperature (°C) or wind (speed and arrows) of one forecast hour over "
                        "the terrain contours, with a colour bar." + CACHE_NOTE)
def forecast_map(request: Request, forecast_id: ForecastId, variable: MapVariablePath, forecaster: ForecasterDep,
                 repository: RepositoryDep, valid_time: ValidTime = None) -> Response:
    """Draw a forecast hour.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        variable: ``rh``, ``t`` or ``wind``.
        forecaster: The loaded model.
        repository: The storage.
        valid_time: The valid time to draw, or None for the first one.

    Returns:
        The PNG image, or 304.
    """
    return handlers.render_forecast_map(request, forecast_id, variable, valid_time, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}/point", response_model=PointResponse, tags=["products"],
            summary="Site weather time series", responses={**CACHED, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description="Weather at the WRF pixel nearest to a site (farm, mine, hydro plant, trekking base): "
                        "temperature in K and °C, RH, dew point, wind speed and direction." + CACHE_NOTE)
def forecast_point(request: Request, forecast_id: ForecastId, lat: Latitude, lon: Longitude,
                   forecaster: ForecasterDep, repository: RepositoryDep) -> Response:
    """Read the forecast at a site.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        lat: Latitude of the site (degrees).
        lon: Longitude of the site (degrees).
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The site time series, or 304.
    """
    return handlers.forecast_point(request, forecast_id, lat, lon, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}/alerts", response_model=AlertsResponse, tags=["products"],
            summary="Frost, strong-wind and dry-air alerts",
            responses={**CACHED, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description="For every forecast hour: share of the area and pixel count under frost, strong wind and "
                        "very dry air, the worst pixel of each and an alert level (rules in the body)." + CACHE_NOTE)
def forecast_alerts(request: Request, forecast_id: ForecastId, query: Annotated[AlertQuery, Query()],
                    forecaster: ForecasterDep, repository: RepositoryDep) -> Response:
    """Compute area alerts of a forecast.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        query: Hazard thresholds and optional elevation limit.
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The alerts body, or 304.
    """
    return handlers.forecast_alerts(request, forecast_id, query, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}/frost", response_model=FrostResponse, tags=["products"],
            summary="Frost probability over the area, at cells or at a site",
            responses={**CACHED, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description=FROST_NOTE + " For every forecast hour: share of the domain with p >= 0.5, expected frozen "
                        "share, highest p and where it is; optionally p at cells given as row:col pairs and at the "
                        "pixel nearest to lat/lon." + CACHE_NOTE)
def forecast_frost(request: Request, forecast_id: ForecastId, forecaster: ForecasterDep, repository: RepositoryDep,
                   threshold_c: FrostThreshold = 0.0, cells: CellsQuery = None, lat: OptionalLatitude = None,
                   lon: OptionalLongitude = None) -> Response:
    """Compute the frost probability of a forecast.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        forecaster: The loaded model.
        repository: The storage.
        threshold_c: Frost threshold in °C.
        cells: Optional ``row:col`` pairs.
        lat: Optional site latitude (degrees), with ``lon``.
        lon: Optional site longitude (degrees), with ``lat``.

    Returns:
        The frost body, or 304.
    """
    return handlers.forecast_frost(request, forecast_id, threshold_c, cells, lat, lon, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}/frost.png", response_class=Response, tags=["products"],
            summary="Frost probability map as a PNG image", responses={**PNG, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description=FROST_NOTE + " One forecast hour on a fixed 0-100 % scale over the terrain contours, with a "
                        "red line where p crosses 50 %." + CACHE_NOTE)
def forecast_frost_map(request: Request, forecast_id: ForecastId, forecaster: ForecasterDep,
                       repository: RepositoryDep, valid_time: ValidTime = None,
                       threshold_c: FrostThreshold = 0.0) -> Response:
    """Draw the frost probability of a forecast hour.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        forecaster: The loaded model.
        repository: The storage.
        valid_time: The valid time to draw, or None for the first one.
        threshold_c: Frost threshold in °C.

    Returns:
        The PNG image, or 304.
    """
    return handlers.render_frost_map(request, forecast_id, valid_time, threshold_c, forecaster, repository)


@router.get("/v1/forecasts/{forecast_id}/recommendations", response_model=RecommendationsResponse,
            tags=["products"], summary="When to do an outdoor activity at a site",
            responses={**CACHED, **INVALID, **NOT_FOUND, **UNAVAILABLE},
            description=HEURISTIC_NOTE + " For the WRF pixel nearest to the site, every forecast hour gets a 0-1 "
                        "score, a status and one reason per rule; consecutive good hours form the best windows "
                        "(UTC and America/Lima time), poor hours are listed to avoid, and a summary sentence in "
                        "Spanish is given. frost_protection also returns act_before, the first frost (or frost-risk) "
                        "hour. Activities and thresholds: GET /v1/activities." + CACHE_NOTE)
def forecast_recommendations(request: Request, forecast_id: ForecastId, activity: ActivityQuery, lat: Latitude,
                             lon: Longitude, forecaster: ForecasterDep, repository: RepositoryDep) -> Response:
    """Plan an activity at a site.

    Args:
        request: The incoming request.
        forecast_id: The forecast identifier.
        activity: The activity to plan.
        lat: Latitude of the site (degrees).
        lon: Longitude of the site (degrees).
        forecaster: The loaded model.
        repository: The storage.

    Returns:
        The recommendations body, or 304.
    """
    return handlers.forecast_recommendations(request, forecast_id, activity, lat, lon, forecaster, repository)


@router.get("/v1/activities", tags=["products"], summary="Activities accepted by the recommendations",
            description=HEURISTIC_NOTE + " The catalogue lists, for each activity, who it is for, what it looks for "
                        "and the ideal and tolerated bounds of each rule, so a client can build a selector.")
def list_activities() -> ActivitiesResponse:
    """List the activities.

    Returns:
        The activity catalogue.
    """
    return handlers.list_activities()
