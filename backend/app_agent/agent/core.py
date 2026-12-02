"""Deep agent: LLM + tools, with its state checkpointed in Supabase Postgres by thread_id."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from app_agent.tools.tools import TOOLS

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.yaml"


@dataclass(frozen=True)
class AgentReply:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)


def create_agent(model: str, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    prompt_config = yaml.safe_load(PROMPT_PATH.read_text(encoding="utf-8"))
    return create_deep_agent(
        model=model,
        tools=TOOLS,
        system_prompt=prompt_config["supervisor_agent"]["system_prompt"],
        checkpointer=checkpointer,
    )


def run_agent(agent: CompiledStateGraph, user_message: str, thread_id: str) -> AgentReply:
    """Runs one turn. Previous turns of the thread are restored from the checkpointer."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    turn = _current_turn(result["messages"])
    return AgentReply(answer=turn[-1].text, tool_calls=_tool_calls(turn))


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
                    "status": result.status if result else "missing",
                }
            )
    return calls


def _parse(content: str | list) -> object:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content
