"""FastAPI application: loads the model bundle and the database pool once, at startup."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from psycopg_pool import ConnectionPool

from service.api import router
from service.predictor import BlendPredictor
from service.repository import PredictionRepository
from service.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("service")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    torch.set_num_threads(settings.torch_threads)
    app.state.predictor = BlendPredictor(settings.artifacts_dir)
    logger.info("Model %s %s loaded", app.state.predictor.name, app.state.predictor.version)

    pool = ConnectionPool(settings.database_conninfo, min_size=1, max_size=settings.database_pool_size, open=False)
    pool.open(wait=True, timeout=30)
    app.state.repository = PredictionRepository(pool)
    app.state.repository.create_schema()
    logger.info("Database ready")
    try:
        yield
    finally:
        pool.close()


app = FastAPI(
    title="WRF downscaling model API",
    description="GFS (17x13) -> WRF (70x35) downscaling over the Cordillera Blanca. Output follows the submission format.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
