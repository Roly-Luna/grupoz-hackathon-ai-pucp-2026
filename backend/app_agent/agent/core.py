"""Deep agent: LLM + tools, with its state checkpointed in Supabase Postgres by thread_id."""

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from deepagents import create_deep_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.tools.tools import TOOLS

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.yaml"
CONTEXT_PREFIX = "[Contexto de la pantalla]"
# Graph node that calls the main LLM; tokens from other nodes (middleware, subagents) are not streamed.
MODEL_NODE = "model"
TOOL_PREVIEW_CHARS = 300
# Separator inserted between the texts of two LLM calls of the same turn (e.g. before and after a tool call).
TEXT_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class AgentReply:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class AgentEvent:
    """One streaming event of a turn: ``token``, ``tool_start``, ``tool_end`` or the final ``reply``.

    ``data`` is the JSON payload of the event; for ``reply`` it is ``{"reply": AgentReply}``.
    """

    name: str
    data: dict[str, Any]


@wrap_tool_call
def tool_errors_as_messages(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]
) -> ToolMessage | Command:
    """Turns an unexpected tool exception into an error result, so one failing tool does not abort the turn.

    Args:
        request: The tool call being executed.
        handler: Runs the tool.

    Returns:
        The tool result, or an error ToolMessage with a Spanish hint for the LLM.
    """
    try:
        return handler(request)
    except GraphBubbleUp:
        raise
    except Exception:
        call = request.tool_call
        logger.exception("Tool %s failed with args %s", call["name"], call.get("args"))
        error = {"error": "La herramienta falló de forma inesperada; explica al usuario que no se pudo obtener el dato."}
        return ToolMessage(
            content=json.dumps(error, ensure_ascii=False), tool_call_id=call["id"], name=call["name"], status="error"
        )


def create_agent(
    model: str | BaseChatModel, checkpointer: BaseCheckpointSaver, tools: Sequence[Any] | None = None
) -> CompiledStateGraph:
    """Builds the deep agent.

    Args:
        model: LLM in ``"<provider>:<model>"`` format, or a chat model instance.
        checkpointer: Saver of the thread state (memory).
        tools: Tools of the agent; defaults to ``app.tools.tools.TOOLS``.

    Returns:
        The compiled LangGraph graph.
    """
    prompt_config = yaml.safe_load(PROMPT_PATH.read_text(encoding="utf-8"))
    return create_deep_agent(
        model=model,
        tools=list(TOOLS if tools is None else tools),
        system_prompt=prompt_config["supervisor_agent"]["system_prompt"],
        middleware=[tool_errors_as_messages],
        checkpointer=checkpointer,
    )


def build_input(user_message: str, context: dict[str, Any] | None) -> dict[str, Any]:
    """Builds the graph input of one turn.

    The screen context, when present, goes as its own human message before the user message: it stays in the thread
    memory, but the user message remains the last human message of the turn.

    Args:
        user_message: What the user typed.
        context: Screen context (forecast id, place, lat/lon, ...); None values are dropped.

    Returns:
        The ``{"messages": [...]}`` input for the graph.
    """
    messages: list[dict[str, str]] = []
    compact = {key: value for key, value in (context or {}).items() if value is not None}
    if compact:
        payload = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        messages.append(
            {
                "role": "user",
                "content": f"{CONTEXT_PREFIX} Datos que el usuario ve ahora en la interfaz (no es una pregunta): {payload}",
            }
        )
    messages.append({"role": "user", "content": user_message})
    return {"messages": messages}


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def run_agent(
    agent: CompiledStateGraph, user_message: str, thread_id: str, context: dict[str, Any] | None = None
) -> AgentReply:
    """Runs one turn. Previous turns of the thread are restored from the checkpointer.

    Args:
        agent: Compiled deep agent.
        user_message: What the user typed.
        thread_id: Conversation id.
        context: Optional screen context.

    Returns:
        The answer and the tool calls of the turn.
    """
    result = agent.invoke(build_input(user_message, context), config=_config(thread_id))
    return reply_from_messages(result["messages"])


def stream_agent(
    agent: CompiledStateGraph, user_message: str, thread_id: str, context: dict[str, Any] | None = None
) -> Iterator[AgentEvent]:
    """Runs one turn and yields its events as they happen (blocking; run it in a worker thread).

    Yields ``token`` events with the incremental answer text of the main LLM, ``tool_start`` when the LLM decides to
    call a tool, ``tool_end`` when the tool returns and, last, ``reply`` with the complete AgentReply. The ``token``
    texts concatenated equal ``reply.answer``.

    Args:
        agent: Compiled deep agent.
        user_message: What the user typed.
        thread_id: Conversation id.
        context: Optional screen context.

    Yields:
        AgentEvent objects, ending with ``reply``.
    """
    config = _config(thread_id)
    added: list[BaseMessage] = []  # AI and tool messages of this turn, in order, from the "updates" stream.
    streamed_any = False  # Some text of this turn was already sent.
    new_call = True  # The next token starts a new LLM call (first one, or after tools).
    for mode, payload in agent.stream(build_input(user_message, context), config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, metadata = payload
            if not isinstance(chunk, AIMessage) or metadata.get("langgraph_node") != MODEL_NODE:
                continue
            text = chunk.text
            if not text:
                continue
            if new_call and streamed_any:
                yield AgentEvent("token", {"text": TEXT_SEPARATOR})
            new_call = False
            streamed_any = True
            yield AgentEvent("token", {"text": text})
        elif mode == "updates":
            for message in _update_messages(payload):
                if isinstance(message, AIMessage | ToolMessage):
                    added.append(message)
                if isinstance(message, AIMessage):
                    new_call = True
                    for call in message.tool_calls:
                        yield AgentEvent("tool_start", {"name": call["name"], "args": call["args"]})
                elif isinstance(message, ToolMessage):
                    yield AgentEvent(
                        "tool_end",
                        {
                            "name": message.name or "",
                            "status": _tool_status(message),
                            "preview": _preview(message.content),
                        },
                    )
    if not any(isinstance(message, AIMessage) for message in added):
        # Unexpected update shape: read the turn back from the checkpointer (one more database round trip).
        added = _current_turn(agent.get_state(config).values["messages"])
    yield AgentEvent("reply", {"reply": _reply_from_turn(added)})


def reply_from_messages(messages: list[BaseMessage]) -> AgentReply:
    """Extracts the answer and tool calls of the last turn from the thread messages.

    Args:
        messages: All the messages of the thread.

    Returns:
        The AgentReply of the turn that follows the last human message.
    """
    return _reply_from_turn(_current_turn(messages))


def _reply_from_turn(turn: list[BaseMessage]) -> AgentReply:
    texts = [message.text for message in turn if isinstance(message, AIMessage) and message.text]
    return AgentReply(answer=TEXT_SEPARATOR.join(texts), tool_calls=_tool_calls(turn))


def _update_messages(update: object) -> list[BaseMessage]:
    """Returns the messages added by the nodes of one ``updates`` stream item."""
    if not isinstance(update, dict):
        return []
    found: list[BaseMessage] = []
    for node_update in update.values():
        if not isinstance(node_update, dict):
            continue
        messages = node_update.get("messages")
        if isinstance(messages, list):
            found.extend(message for message in messages if isinstance(message, BaseMessage))
    return found


def _preview(content: str | list) -> str:
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
    return text if len(text) <= TOOL_PREVIEW_CHARS else text[: TOOL_PREVIEW_CHARS - 1] + "…"


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    last_human = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
    return messages[last_human + 1 :]


def _tool_calls(turn: list[BaseMessage]) -> list[dict]:
    """Pairs each tool call of the turn with its result."""
    results = {message.tool_call_id: message for message in turn if isinstance(message, ToolMessage)}
    calls = []
    for message in turn:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(call["id"])
            calls.append(
                {
                    "name": call["name"],
                    "args": call["args"],
                    "result": _parse(result.content) if result else None,
                    "status": _tool_status(result) if result else "missing",
                }
            )
    return calls


def _tool_status(message: ToolMessage) -> str:
    """Returns "error" when the tool failed or returned an ``{"error": ...}`` object, else "success"."""
    if message.status == "error":
        return "error"
    parsed = _parse(message.content)
    return "error" if isinstance(parsed, dict) and "error" in parsed else "success"


def _parse(content: str | list) -> object:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content
