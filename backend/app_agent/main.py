"""Agent API: one deep agent whose memory and conversation log live in Supabase."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app_agent.agent.core import create_agent
from app_agent.api import router
from app_agent.repository import ConversationRepository
from app_agent.settings import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    # PostgresSaver requires autocommit, no server-side prepared statements and dict rows.
    pool = ConnectionPool(
        settings.database_conninfo,
        min_size=1,
        max_size=settings.database_pool_size,
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
        open=False,
    )
    pool.open(wait=True, timeout=30)
    try:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        app.state.repository = ConversationRepository(pool)
        app.state.repository.create_schema()
        app.state.agent = create_agent(settings.agent_model, checkpointer)
        logger.info("Agent ready with model %s", settings.agent_model)
        yield
    finally:
        pool.close()


app = FastAPI(
    title="Weather agent API",
    description="Chat agent for the GFS -> WRF downscaling challenge. It calls the model API as a tool.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)
