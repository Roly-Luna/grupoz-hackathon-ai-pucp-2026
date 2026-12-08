"""FastAPI application: loads the model and the database pool once, at startup."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import ConnectionPool

from service import API_VERSION
from service.api import router
from service.core.blend import V10bForecaster
from service.core.live_gfs import LiveGfsProvider
from service.handlers import Forecaster, invalid_request
from service.repository import ForecastRepository, PostgresForecastRepository, StorageUnavailableError
from service.schemas import EXAMPLE_MODELS
from service.settings import Settings, get_settings

DESCRIPTION = (
    "Real-time downscaling of GFS forecasts (17 x 13 grid, 0.25°) to WRF-like maps (70 x 35 grid, about 3 km) over "
    "the Cordillera Blanca, Peru, with the v10b ensemble (Kaggle public score 0.52618). Send hourly GFS frames to "
    "POST /v1/forecasts; every forecast is stored and can be read back as JSON, PNG maps, a site time series, "
    "area alerts or rule-based activity recommendations, all linked from the forecast body (links), and as a "
    "calibrated frost probability (GET /v1/forecasts/{id}/frost and frost.png). Stored "
    "forecasts never change, so their GET responses are cacheable (Cache-Control immutable, ETag, If-None-Match). "
    "GET /v1/model describes the expected input. The current GFS comes from Open-Meteo: GET /v1/gfs/latest serves "
    "the cached download and POST /v1/forecasts/live forecasts a day from it."
)
CORS_METHODS = ["GET", "POST", "DELETE"]
CORS_EXPOSED_HEADERS = ["Location", "ETag", "X-GFS-Warning"]
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("service")


def open_repository(settings: Settings) -> tuple[PostgresForecastRepository, ConnectionPool] | None:
    """Open the database pool and create the schema when the database settings are present.

    Args:
        settings: The service settings.

    Returns:
        The repository and its pool, or None when no database is configured.
    """
    if settings.database_conninfo is None:
        logger.warning("DATABASE_HOST / DATABASE_USER / DATABASE_PASSWORD not set: forecasts cannot be stored")
        return None
    pool = ConnectionPool(settings.database_conninfo, min_size=1, max_size=settings.database_pool_size, open=False)
    pool.open(wait=False)
    repository = PostgresForecastRepository(pool)
    try:
        repository.ensure_schema()
    except StorageUnavailableError:
        logger.warning("Database unreachable at startup; the schema will be created on first use")
    return repository, pool


def open_live_gfs(settings: Settings) -> LiveGfsProvider | None:
    """Create the Open-Meteo GFS provider and start its first download in the background.

    Args:
        settings: The service settings.

    Returns:
        The provider, or None when GFS_LIVE is false.
    """
    if not settings.gfs_live:
        logger.info("GFS_LIVE=false: GET /v1/gfs/latest and POST /v1/forecasts/live answer 503")
        return None
    from service.core.gfs_forecast import get_gfs_forecast  # imports requests only when the live GFS is on

    provider = LiveGfsProvider(
        settings.gfs_cache_dir,
        lambda past, ahead: get_gfs_forecast(forecast_hours=ahead, past_hours=past),
        max_age_h=settings.gfs_cache_max_age_h, past_hours=settings.gfs_past_hours,
        forecast_hours=settings.gfs_forecast_hours, wait_s=settings.gfs_wait_s,
    )
    if not provider.is_fresh(provider.snapshot):
        provider.start_refresh()
    return provider


@asynccontextmanager
async def runtime_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model bundle and open the database pool for the lifetime of the app.

    Args:
        app: The application whose state receives ``forecaster`` and ``repository``.

    Yields:
        Control to the running application; the pool is closed on shutdown.
    """
    settings = get_settings()
    torch.set_num_threads(settings.torch_threads)
    app.state.forecaster = V10bForecaster.load(settings.bundle_dir)
    logger.info("Model loaded from %s", settings.bundle_dir)
    storage = open_repository(settings)
    app.state.repository = None if storage is None else storage[0]
    app.state.live_gfs = open_live_gfs(settings)
    try:
        yield
    finally:
        if storage is not None:
            storage[1].close()


def add_cors(app: FastAPI, origins: list[str]) -> None:
    """Let browsers on other origins call the API (GET, POST, DELETE; Location and ETag readable).

    Args:
        app: The application.
        origins: Allowed origins (``*`` for any); empty leaves CORS disabled.
    """
    if not origins:
        return
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=CORS_METHODS, allow_headers=["*"],
                       expose_headers=CORS_EXPOSED_HEADERS)
    logger.info("CORS enabled for %s", ", ".join(origins))


def openapi_with_null_examples(app: FastAPI) -> Callable[[], dict[str, Any]]:
    """Build the OpenAPI generator of the app, keeping the null values of the response examples.

    FastAPI drops every null value from the OpenAPI document, which would hide the open bounds (null) of the
    activity rules and other optional fields of the examples; they are put back from the models.

    Args:
        app: The application.

    Returns:
        The function FastAPI calls to get the OpenAPI document (cached after the first call).
    """
    def openapi() -> dict[str, Any]:
        if app.openapi_schema is None:
            document = FastAPI.openapi(app)
            components = document["components"]["schemas"]
            for model in EXAMPLE_MODELS:
                components[model.__name__]["examples"] = model.model_config["json_schema_extra"]["examples"]
        return app.openapi_schema
    return openapi


def create_app(forecaster: Forecaster | None = None, repository: ForecastRepository | None = None,
               settings: Settings | None = None, live_gfs: LiveGfsProvider | None = None) -> FastAPI:
    """Build the application.

    With both ``forecaster`` and ``repository`` the app uses them as they are (tests); otherwise the model and the
    database are loaded at startup from the environment settings.

    Args:
        forecaster: A ready model, or None to load the v10b bundle at startup.
        repository: A ready storage, or None to connect to Postgres at startup.
        settings: Settings that configure CORS, or None to read them from the environment.
        live_gfs: A ready Open-Meteo GFS provider (tests); in production it is created at startup.

    Returns:
        The FastAPI application.
    """
    injected = forecaster is not None and repository is not None
    app = FastAPI(title="JADNet v10b downscaling API", description=DESCRIPTION, version=API_VERSION,
                  lifespan=None if injected else runtime_lifespan)
    app.state.forecaster = forecaster
    app.state.repository = repository
    app.state.live_gfs = live_gfs
    app.add_exception_handler(RequestValidationError, invalid_request)
    add_cors(app, (settings or get_settings()).cors_origin_list)
    app.include_router(router)
    app.openapi = openapi_with_null_examples(app)
    return app


app = create_app()
