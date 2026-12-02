"""Request and response bodies of the agent API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

THREAD_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"thread_id": "user-42", "message": "¿Qué temperatura predice el modelo para 2024070212_10_20?"}
            ]
        },
    )

    thread_id: str = Field(min_length=1, max_length=128, pattern=THREAD_ID_PATTERN, description="Conversation id; reuse it to keep memory.")
    message: str = Field(min_length=1, max_length=4000, description="User message in natural language.")


class ToolCall(BaseModel):
    name: str
    args: dict
    result: object | None
    status: str


class ChatResponse(BaseModel):
    message_id: int
    thread_id: str
    created_at: datetime
    model: str
    answer: str
    tool_calls: list[ToolCall]
    latency_ms: float


class Health(BaseModel):
    status: str
    database: str
    model_api: str
