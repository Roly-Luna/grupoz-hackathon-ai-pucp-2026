"""HTTP endpoints of the agent API."""

import logging
import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langgraph.graph.state import CompiledStateGraph

from app_agent.agent.core import run_agent
from app_agent.repository import ConversationRepository, ConversationTurn
from app_agent.schemas import ChatRequest, ChatResponse, Health
from app_agent.settings import Settings, get_settings

logger = logging.getLogger(__name__)
router = APIRouter()


def _agent(request: Request) -> CompiledStateGraph:
    return request.app.state.agent


def _repository(request: Request) -> ConversationRepository:
    return request.app.state.repository


Agent = Annotated[CompiledStateGraph, Depends(_agent)]
Repository = Annotated[ConversationRepository, Depends(_repository)]
AppSettings = Annotated[Settings, Depends(get_settings)]


@router.get("/health", tags=["health"])
def health(repository: Repository, settings: AppSettings) -> Health:
    try:
        model_api = httpx.get(f"{settings.model_api_url}/health", timeout=5).json().get("status", "error")
    except httpx.HTTPError:
        model_api = "unreachable"
    return Health(status="ok", database="ok" if repository.ping() else "error", model_api=model_api)


def _chat_response(body: ChatRequest, agent: CompiledStateGraph, repository: ConversationRepository, settings: Settings) -> ChatResponse:
    """Run one agent turn, persist it, and build the public response."""
    started = time.perf_counter()
    try:
        reply = run_agent(agent, body.message, body.thread_id)
    except Exception:
        logger.exception("Agent failed on thread %s", body.thread_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The agent could not answer; try again.") from None
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    turn = ConversationTurn(
        thread_id=body.thread_id,
        user_message=body.message,
        ai_message=reply.answer,
        tool_calls=reply.tool_calls,
        model=settings.agent_model,
        latency_ms=latency_ms,
    )
    message_id, created_at = repository.save(turn)
    return ChatResponse(
        message_id=message_id,
        thread_id=body.thread_id,
        created_at=created_at,
        model=settings.agent_model,
        answer=reply.answer,
        tool_calls=reply.tool_calls,
        latency_ms=latency_ms,
    )


@router.post("/v1/chat", tags=["chat"])
def chat(body: ChatRequest, agent: Agent, repository: Repository, settings: AppSettings) -> ChatResponse:
    """Sends a message to the agent in a thread; the agent may call the model tools."""
    return _chat_response(body, agent, repository, settings)


@router.post("/v1/chat/stream", tags=["chat"])
async def chat_stream(body: ChatRequest, agent: Agent, repository: Repository, settings: AppSettings) -> StreamingResponse:
    """Stream the completed answer progressively as SSE events.

    The provider call is completed once so tools and persistence remain consistent;
    the already-generated answer is then delivered in small chunks for responsive UI.
    """
    response = await asyncio.to_thread(_chat_response, body, agent, repository, settings)

    async def events() -> AsyncIterator[str]:
        words = response.answer.split(" ")
        for index, word in enumerate(words):
            chunk = word if index == 0 else f" {word}"
            yield f"event: token\ndata: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
            await asyncio.sleep(0.018)
        yield f"event: complete\ndata: {response.model_dump_json()}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
