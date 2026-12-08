"""Agent API: one deep agent whose memory and conversation log live in Postgres."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.agent.core import create_agent
from app.api import router
from app.repository import ConversationRepository
from app.settings import get_settings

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
        app.state.checkpointer = checkpointer
        app.state.repository = ConversationRepository(pool)
        app.state.repository.create_schema()
        app.state.agent = create_agent(settings.agent_model, checkpointer)
        logger.info("Agent ready with model %s", settings.agent_model)
        yield
    finally:
        pool.close()


app = FastAPI(
    title="Andes 3 km agent API",
    description=(
        "Chat assistant for mountain weather in the Cordillera Blanca (3 km frost, temperature, humidity and wind"
        " forecasts). It calls the model API through its tools, streams answers as Server-Sent Events and keeps"
        " the conversations per thread."
    ),
    version="2.0.0",
    lifespan=lifespan,
)
app.include_router(router)
