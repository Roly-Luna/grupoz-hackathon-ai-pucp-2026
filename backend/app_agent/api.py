"""HTTP endpoints of the agent API."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from app.agent.core import AgentReply, run_agent, stream_agent
from app.repository import ConversationRepository, ConversationTurn
from app.schemas import (
    CLIENT_ID_PATTERN,
    THREAD_ID_PATTERN,
    ChatRequest,
    ChatResponse,
    Health,
    ThreadList,
    ThreadMessage,
    ThreadMessages,
    ThreadSummary,
)
from app.settings import Settings, get_settings

logger = logging.getLogger(__name__)
router = APIRouter()

AGENT_ERROR_MESSAGE = "El asistente no pudo responder; inténtalo de nuevo en unos segundos."
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _agent(request: Request) -> CompiledStateGraph:
    return request.app.state.agent


def _repository(request: Request) -> ConversationRepository:
    return request.app.state.repository


def _checkpointer(request: Request) -> BaseCheckpointSaver:
    return request.app.state.checkpointer


Agent = Annotated[CompiledStateGraph, Depends(_agent)]
Repository = Annotated[ConversationRepository, Depends(_repository)]
Checkpointer = Annotated[BaseCheckpointSaver, Depends(_checkpointer)]
AppSettings = Annotated[Settings, Depends(get_settings)]
ThreadId = Annotated[str, Path(min_length=1, max_length=128, pattern=THREAD_ID_PATTERN)]


@router.get("/health", tags=["health"])
def health(repository: Repository, settings: AppSettings) -> Health:
    try:
        model_api = httpx.get(f"{settings.model_api_url}/health", timeout=5).json().get("status", "error")
    except httpx.HTTPError:
        model_api = "unreachable"
    return Health(status="ok", database="ok" if repository.ping() else "error", model_api=model_api)


def _context(body: ChatRequest) -> dict[str, Any] | None:
    return body.context.model_dump() if body.context else None


def _store_turn(
    repository: ConversationRepository, settings: Settings, body: ChatRequest, reply: AgentReply, latency_ms: float
) -> ChatResponse:
    """Stores one exchange in the log (only the user's text, never the screen context) and builds the response."""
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


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


@router.post("/v1/chat", tags=["chat"])
def chat(body: ChatRequest, agent: Agent, repository: Repository, settings: AppSettings) -> ChatResponse:
    """Sends a message to the agent in a thread and waits for the whole answer; the agent may call the model tools."""
    started = time.perf_counter()
    try:
        reply = run_agent(agent, body.message, body.thread_id, _context(body))
    except Exception:
        logger.exception("Agent failed on thread %s", body.thread_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The agent could not answer; try again.") from None
    return _store_turn(repository, settings, body, reply, _elapsed_ms(started))


def sse_event(name: str, data: Any) -> str:
    """Formats one Server-Sent Event.

    Args:
        name: Event name.
        data: JSON-serializable payload, or a pre-serialized JSON string.

    Returns:
        The ``event: <name>\\ndata: <json>\\n\\n`` frame.
    """
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {name}\ndata: {payload}\n\n"


def _run_stream_turn(
    agent: CompiledStateGraph,
    repository: ConversationRepository,
    settings: Settings,
    body: ChatRequest,
    emit: Any,
) -> None:
    """Runs one streamed turn in a worker thread, stores it and emits its SSE frames through ``emit``.

    The turn is stored even if the client disconnects midway, so the log matches the agent memory.
    """
    started = time.perf_counter()
    try:
        reply: AgentReply | None = None
        for event in stream_agent(agent, body.message, body.thread_id, _context(body)):
            if event.name == "reply":
                reply = event.data["reply"]
            else:
                emit(sse_event(event.name, event.data))
        if reply is None:
            raise RuntimeError("The agent stream ended without a reply.")
        response = _store_turn(repository, settings, body, reply, _elapsed_ms(started))
        emit(sse_event("done", response.model_dump_json()))
    except Exception:
        logger.exception("Streamed agent turn failed on thread %s", body.thread_id)
        emit(sse_event("error", {"message": AGENT_ERROR_MESSAGE}))


async def _sse_stream(
    agent: CompiledStateGraph, repository: ConversationRepository, settings: Settings, body: ChatRequest
) -> AsyncIterator[str]:
    """Relays the frames of the worker thread, with a comment ping while it is quiet."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def emit(frame: str | None) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, frame)

    def worker() -> None:
        try:
            _run_stream_turn(agent, repository, settings, body, emit)
        finally:
            emit(None)

    yield sse_event("start", {"thread_id": body.thread_id})
    task = loop.run_in_executor(None, worker)
    while True:
        try:
            frame = await asyncio.wait_for(queue.get(), timeout=settings.stream_ping_seconds)
        except TimeoutError:
            yield ": ping\n\n"
            continue
        if frame is None:
            break
        yield frame
    await task


@router.post(
    "/v1/chat/stream",
    tags=["chat"],
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "Server-Sent Events."}},
)
async def chat_stream(body: ChatRequest, agent: Agent, repository: Repository, settings: AppSettings) -> StreamingResponse:
    """Same as /v1/chat, but streams the answer as Server-Sent Events.

    Events: ``start``, then ``token`` / ``tool_start`` / ``tool_end`` as they happen, and ``done`` (the ChatResponse,
    once stored) or ``error``. A ``: ping`` comment is sent while the agent is quiet.
    """
    return StreamingResponse(
        _sse_stream(agent, repository, settings, body), media_type="text/event-stream", headers=SSE_HEADERS
    )


@router.get("/v1/threads", tags=["threads"])
def list_threads(
    repository: Repository,
    client_id: Annotated[str, Query(pattern=CLIENT_ID_PATTERN, description="Browser id; threads are '<client_id>.*'.")],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ThreadList:
    """Lists the conversations of one browser, newest first."""
    rows = repository.list_threads(client_id, limit)
    return ThreadList(threads=[ThreadSummary(**vars(row)) for row in rows])


@router.get("/v1/threads/{thread_id}/messages", tags=["threads"])
def list_thread_messages(thread_id: ThreadId, repository: Repository) -> ThreadMessages:
    """Returns the exchanges of a conversation, oldest first (without the screen context)."""
    rows = repository.list_messages(thread_id)
    if rows is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Thread not found.")
    return ThreadMessages(thread_id=thread_id, messages=[ThreadMessage(**vars(row)) for row in rows])


@router.delete("/v1/threads/{thread_id}", tags=["threads"], status_code=status.HTTP_204_NO_CONTENT)
def delete_thread(thread_id: ThreadId, repository: Repository, checkpointer: Checkpointer) -> Response:
    """Deletes a conversation: its log rows and the agent memory (LangGraph checkpoints)."""
    has_memory = checkpointer.get_tuple({"configurable": {"thread_id": thread_id}}) is not None
    had_log = repository.delete_thread(thread_id)
    if has_memory:
        checkpointer.delete_thread(thread_id)
    if not (had_log or has_memory):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Thread not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
