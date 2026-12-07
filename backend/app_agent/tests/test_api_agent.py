"""API tests of the agent service, without LLM nor database.

The agent is the real deepagents graph driven by a scripted fake chat model and an in-memory checkpointer, so the
streaming, the context block and the tool events go through the actual LangGraph code. The conversation log and the
checkpoint deletion use in-memory fakes.

Run from the repository root: ``.venv/bin/python -m pytest app/tests -q``.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.core import CONTEXT_PREFIX, create_agent
from app.api import router
from app.repository import ConversationTurn, MessageRow, ThreadRow, escape_like, shorten
from app.settings import Settings, get_settings

CLIENT_ID = "testclient01"
THREAD = f"{CLIENT_ID}.abc123"


# --------------------------------------------------------------------------- fakes


class ScriptedChatModel(BaseChatModel):
    """Chat model that replays scripted AI messages; text is streamed word by word."""

    script: list[AIMessage]
    seen: list[list[BaseMessage]] = []
    delay_seconds: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        time.sleep(self.delay_seconds)
        return self.script.pop(0)

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _stream(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        message = self._next(messages)
        if message.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(message.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))
            return
        words = message.content.split(" ")
        for i, word in enumerate(words):
            text = word if i == len(words) - 1 else word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
            if run_manager:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk


def get_frost_risk(forecast_id: str, threshold_c: float = 0.0) -> dict:
    """Frost probability of a forecast (test double).

    Args:
        forecast_id: Forecast id.
        threshold_c: Frost threshold in °C.
    """
    if forecast_id == "missing":
        raise ValueError("unknown forecast")
    return {"forecast_id": forecast_id, "max_area_pct": 41.2, "hours": ["01:00", "04:00"]}


@dataclass
class FakeRepository:
    threads: dict[str, dict[str, Any]] = field(default_factory=dict)
    saved: list[ConversationTurn] = field(default_factory=list)

    def ping(self) -> bool:
        return True

    def save(self, turn: ConversationTurn) -> tuple[int, datetime]:
        now = datetime.now(UTC)
        thread = self.threads.setdefault(turn.thread_id, {"created_at": now, "messages": []})
        thread["updated_at"] = now
        message_id = len(self.saved) + 1
        self.saved.append(turn)
        thread["messages"].append(
            MessageRow(
                id=message_id,
                created_at=now,
                user_message=turn.user_message,
                ai_message=turn.ai_message,
                tool_calls=turn.tool_calls,
                latency_ms=turn.latency_ms,
            )
        )
        return message_id, now

    def list_threads(self, client_id: str, limit: int) -> list[ThreadRow]:
        rows = [
            ThreadRow(
                thread_id=thread_id,
                title=shorten(data["messages"][0].user_message, 60),
                created_at=data["created_at"],
                updated_at=data["updated_at"],
                message_count=len(data["messages"]),
                last_message_preview=shorten(data["messages"][-1].ai_message, 120),
            )
            for thread_id, data in self.threads.items()
            if thread_id.startswith(client_id + ".")
        ]
        return sorted(rows, key=lambda row: row.updated_at, reverse=True)[:limit]

    def list_messages(self, thread_id: str) -> list[MessageRow] | None:
        thread = self.threads.get(thread_id)
        return None if thread is None else list(thread["messages"])

    def delete_thread(self, thread_id: str) -> bool:
        return self.threads.pop(thread_id, None) is not None


class FailingAgent:
    """Agent whose run always fails, to check the error paths."""

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("LLM down")

    def stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        raise RuntimeError("LLM down")


# --------------------------------------------------------------------------- fixtures


@dataclass
class Harness:
    client: TestClient
    repository: FakeRepository
    checkpointer: InMemorySaver
    model: ScriptedChatModel
    app: FastAPI


def make_harness(script: list[AIMessage], *, ping_seconds: float = 15, delay_seconds: float = 0.0) -> Harness:
    model = ScriptedChatModel(script=list(script), seen=[], delay_seconds=delay_seconds)
    checkpointer = InMemorySaver()
    app = FastAPI()
    app.include_router(router)
    app.state.agent = create_agent(model, checkpointer, tools=[get_frost_risk])
    app.state.checkpointer = checkpointer
    app.state.repository = FakeRepository()
    settings = Settings(
        database_host="db", database_user="u", database_password="p", agent_model="fake:scripted",
        stream_ping_seconds=ping_seconds,
    )
    app.dependency_overrides[get_settings] = lambda: settings
    return Harness(TestClient(app), app.state.repository, checkpointer, model, app)


def tool_then_answer(answer: str = "Sí, habrá helada entre 01:00 y 04:00.") -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[{"name": "get_frost_risk", "args": {"forecast_id": "fc1"}, "id": "call-1"}]),
        AIMessage(content=answer),
    ]


def parse_sse(body: str) -> list[tuple[str, Any]]:
    """Parses an SSE body into (event, data) pairs; comments become ("comment", text)."""
    events = []
    for frame in body.split("\n\n"):
        if not frame:
            continue
        if frame.startswith(":"):
            events.append(("comment", frame[1:].strip()))
            continue
        lines = dict(line.split(": ", 1) for line in frame.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize("path", ["/v1/chat", "/v1/chat/stream"])
@pytest.mark.parametrize(
    "body",
    [
        {"thread_id": THREAD},
        {"thread_id": THREAD, "message": ""},
        {"thread_id": "bad id!", "message": "hola"},
        {"thread_id": "x" * 129, "message": "hola"},
        {"thread_id": THREAD, "message": "x" * 4001},
        {"thread_id": THREAD, "message": "hola", "extra": 1},
        {"thread_id": THREAD, "message": "hola", "context": {"day": "02/07/2024"}},
        {"thread_id": THREAD, "message": "hola", "context": {"summary": "x" * 1501}},
        {"thread_id": THREAD, "message": "hola", "context": {"lat": 120}},
    ],
)
def test_chat_rejects_invalid_bodies(path: str, body: dict) -> None:
    harness = make_harness([])
    assert harness.client.post(path, json=body).status_code == 422


# --------------------------------------------------------------------------- /v1/chat


def test_chat_is_backward_compatible_without_context() -> None:
    harness = make_harness(tool_then_answer())
    response = harness.client.post("/v1/chat", json={"thread_id": THREAD, "message": "¿Habrá helada?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"message_id", "thread_id", "created_at", "model", "answer", "tool_calls", "latency_ms"}
    assert body["answer"] == "Sí, habrá helada entre 01:00 y 04:00."
    assert body["model"] == "fake:scripted"
    assert body["tool_calls"] == [
        {
            "name": "get_frost_risk",
            "args": {"forecast_id": "fc1"},
            "result": {"forecast_id": "fc1", "max_area_pct": 41.2, "hours": ["01:00", "04:00"]},
            "status": "success",
        }
    ]
    humans = [m.content for m in harness.model.seen[0] if isinstance(m, HumanMessage)]
    assert humans == ["¿Habrá helada?"]


def test_chat_sends_context_as_separate_block_and_stores_only_user_text() -> None:
    harness = make_harness([AIMessage(content="Hola.")])
    context = {"forecast_id": "fc1", "place": "Huaraz", "lat": -9.53, "lon": -77.53, "activity": None}
    response = harness.client.post("/v1/chat", json={"thread_id": THREAD, "message": "¿Qué ves?", "context": context})

    assert response.status_code == 200
    humans = [m for m in harness.model.seen[0] if isinstance(m, HumanMessage)]
    assert [m.content for m in humans][-1] == "¿Qué ves?"
    assert humans[-2].content.startswith(CONTEXT_PREFIX)
    assert '"forecast_id":"fc1"' in humans[-2].content and "activity" not in humans[-2].content
    assert harness.repository.saved[0].user_message == "¿Qué ves?"


def test_chat_returns_502_when_the_agent_fails() -> None:
    harness = make_harness([])
    harness.app.state.agent = FailingAgent()
    response = harness.client.post("/v1/chat", json={"thread_id": THREAD, "message": "hola"})
    assert response.status_code == 502
    assert harness.repository.saved == []


# --------------------------------------------------------------------------- /v1/chat/stream


def test_stream_emits_events_in_order_and_stores_the_turn() -> None:
    harness = make_harness(tool_then_answer())
    response = harness.client.post(
        "/v1/chat/stream", json={"thread_id": THREAD, "message": "¿Habrá helada?", "context": {"forecast_id": "fc1"}}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert all(frame.startswith(("event: ", ":")) for frame in response.text.split("\n\n") if frame)

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "start" and events[0][1] == {"thread_id": THREAD}
    assert names[1:3] == ["tool_start", "tool_end"]
    assert events[1][1] == {"name": "get_frost_risk", "args": {"forecast_id": "fc1"}}
    assert events[2][1]["name"] == "get_frost_risk" and events[2][1]["status"] == "success"
    assert "41.2" in events[2][1]["preview"] and len(events[2][1]["preview"]) <= 300
    tokens = [data["text"] for name, data in events if name == "token"]
    assert len(tokens) > 3
    assert names[-1] == "done" and set(names[3:-1]) == {"token"}

    done = events[-1][1]
    assert set(done) == {"message_id", "thread_id", "created_at", "model", "answer", "tool_calls", "latency_ms"}
    assert done["answer"] == "".join(tokens) == "Sí, habrá helada entre 01:00 y 04:00."
    assert done["tool_calls"][0]["status"] == "success"
    assert harness.repository.saved[0].user_message == "¿Habrá helada?"
    assert harness.repository.saved[0].ai_message == done["answer"]


def test_stream_keeps_thread_memory_between_turns() -> None:
    harness = make_harness([AIMessage(content="Primera respuesta."), AIMessage(content="Segunda respuesta.")])
    for message in ("uno", "dos"):
        harness.client.post("/v1/chat/stream", json={"thread_id": THREAD, "message": message})
    second_call = [m.content for m in harness.model.seen[1] if isinstance(m, HumanMessage | AIMessage)]
    assert second_call[-3:] == ["uno", "Primera respuesta.", "dos"]


def test_stream_reports_tool_errors() -> None:
    script = [
        AIMessage(content="", tool_calls=[{"name": "get_frost_risk", "args": {"forecast_id": "missing"}, "id": "c1"}]),
        AIMessage(content="No encontré ese pronóstico."),
    ]
    harness = make_harness(script)
    events = parse_sse(harness.client.post("/v1/chat/stream", json={"thread_id": THREAD, "message": "x"}).text)
    tool_end = next(data for name, data in events if name == "tool_end")
    assert tool_end["status"] == "error"
    assert events[-1][0] == "done"


def test_stream_emits_error_event_and_stores_nothing_on_failure() -> None:
    harness = make_harness([])
    harness.app.state.agent = FailingAgent()
    events = parse_sse(harness.client.post("/v1/chat/stream", json={"thread_id": THREAD, "message": "hola"}).text)
    assert [name for name, _ in events] == ["start", "error"]
    assert "LLM down" not in events[1][1]["message"]
    assert harness.repository.saved == []


def test_stream_pings_while_the_agent_is_quiet() -> None:
    harness = make_harness([AIMessage(content="Listo.")], ping_seconds=0.05, delay_seconds=0.3)
    events = parse_sse(harness.client.post("/v1/chat/stream", json={"thread_id": THREAD, "message": "hola"}).text)
    assert ("comment", "ping") in events
    assert events[0][0] == "start" and events[-1][0] == "done"


def test_stream_stores_the_turn_even_if_the_client_disconnects() -> None:
    harness = make_harness([AIMessage(content="Respuesta larga del asistente.")], delay_seconds=0.2)
    with harness.client.stream("POST", "/v1/chat/stream", json={"thread_id": THREAD, "message": "hola"}) as response:
        next(response.iter_lines())  # Read only the start event, then drop the connection.
    deadline = time.monotonic() + 5
    while not harness.repository.saved and time.monotonic() < deadline:
        time.sleep(0.05)
    assert harness.repository.saved and harness.repository.saved[0].ai_message.startswith("Respuesta")


# --------------------------------------------------------------------------- threads


def test_threads_list_messages_and_delete() -> None:
    harness = make_harness([AIMessage(content="Respuesta A."), AIMessage(content="Respuesta B."), AIMessage(content="C.")])
    client = harness.client
    long_question = "¿Cuándo conviene fumigar en Carhuaz mañana por la mañana si el viento está fuerte y seco?"
    client.post("/v1/chat", json={"thread_id": THREAD, "message": long_question})
    client.post("/v1/chat", json={"thread_id": THREAD, "message": "¿Y en Yungay?"})
    client.post("/v1/chat", json={"thread_id": "otherclient9.zzz", "message": "hola"})

    listed = client.get("/v1/threads", params={"client_id": CLIENT_ID}).json()["threads"]
    assert [t["thread_id"] for t in listed] == [THREAD]
    thread = listed[0]
    assert set(thread) == {"thread_id", "title", "created_at", "updated_at", "message_count", "last_message_preview"}
    assert thread["message_count"] == 2
    assert len(thread["title"]) == 60 and thread["title"].endswith("…")
    assert thread["last_message_preview"] == "Respuesta B."

    messages = client.get(f"/v1/threads/{THREAD}/messages").json()
    assert messages["thread_id"] == THREAD
    assert [m["user_message"] for m in messages["messages"]] == [long_question, "¿Y en Yungay?"]
    assert set(messages["messages"][0]) == {"id", "created_at", "user_message", "ai_message", "tool_calls", "latency_ms"}

    config = {"configurable": {"thread_id": THREAD}}
    assert harness.checkpointer.get_tuple(config) is not None
    assert client.delete(f"/v1/threads/{THREAD}").status_code == 204
    assert harness.checkpointer.get_tuple(config) is None
    assert client.get(f"/v1/threads/{THREAD}/messages").status_code == 404
    assert client.delete(f"/v1/threads/{THREAD}").status_code == 404
    assert client.get("/v1/threads", params={"client_id": CLIENT_ID}).json() == {"threads": []}


@pytest.mark.parametrize("client_id", ["short", "x" * 41, "abc%def12", "abcd.efgh", "abc def12"])
def test_threads_list_rejects_invalid_client_ids(client_id: str) -> None:
    harness = make_harness([])
    assert harness.client.get("/v1/threads", params={"client_id": client_id}).status_code == 422


def test_threads_list_validates_limit_and_requires_client_id() -> None:
    harness = make_harness([])
    assert harness.client.get("/v1/threads").status_code == 422
    assert harness.client.get("/v1/threads", params={"client_id": CLIENT_ID, "limit": 0}).status_code == 422
    assert harness.client.get("/v1/threads", params={"client_id": CLIENT_ID, "limit": 101}).status_code == 422


def test_unknown_thread_is_404() -> None:
    harness = make_harness([])
    assert harness.client.get("/v1/threads/nope.123/messages").status_code == 404
    assert harness.client.delete("/v1/threads/nope.123").status_code == 404
    assert harness.client.get("/v1/threads/bad id/messages").status_code == 422


# --------------------------------------------------------------------------- helpers


def test_escape_like_escapes_wildcards() -> None:
    assert escape_like("ab_c%d\\e.") == "ab\\_c\\%d\\\\e."


def test_shorten_collapses_whitespace_and_truncates() -> None:
    assert shorten("  hola \n mundo ", 60) == "hola mundo"
    assert shorten("a" * 70, 60) == "a" * 59 + "…"


def test_worker_thread_does_not_block_the_event_loop() -> None:
    """Two streams at once finish in about the time of one, so the graph runs off the event loop."""
    harness = make_harness([AIMessage(content="Uno."), AIMessage(content="Dos.")], delay_seconds=0.5)
    results: list[int] = []

    def call(thread: str) -> None:
        results.append(harness.client.post("/v1/chat/stream", json={"thread_id": thread, "message": "x"}).status_code)

    started = time.perf_counter()
    workers = [threading.Thread(target=call, args=(f"{CLIENT_ID}.{i}",)) for i in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert results == [200, 200]
    assert time.perf_counter() - started < 0.95
