"""Request and response bodies of the agent API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

THREAD_ID_PATTERN = r"^[A-Za-z0-9_.:-]+$"
CLIENT_ID_PATTERN = r"^[A-Za-z0-9_-]{8,40}$"


class ChatContext(BaseModel):
    """What the user is looking at in the web UI when sending the message.

    It reaches the agent as a separate "[Contexto de la pantalla]" block before the user message; it is never stored
    as the user's message nor shown back in the conversation history. Unknown fields are ignored so that a newer
    frontend does not break an older API.
    """

    model_config = ConfigDict(extra="ignore")

    forecast_id: str | None = Field(default=None, max_length=128, description="Forecast on screen (model API id).")
    day: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Selected day, YYYY-MM-DD.")
    valid_time: str | None = Field(default=None, max_length=40, description="Selected valid time, ISO 8601.")
    place: str | None = Field(default=None, max_length=120, description="Selected place name.")
    lat: float | None = Field(default=None, ge=-90, le=90, description="Selected point latitude.")
    lon: float | None = Field(default=None, ge=-180, le=180, description="Selected point longitude.")
    activity: str | None = Field(default=None, max_length=64, description="Selected activity id.")
    summary: str | None = Field(default=None, max_length=1500, description="Compact summary of what is on screen.")


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "thread_id": "k3f9a0b1c2d3.m1x2y3",
                    "message": "¿Habrá helada esta noche en Huaraz?",
                    "context": {
                        "forecast_id": "fc_2024070200_ab12cd",
                        "day": "2024-07-02",
                        "place": "Huaraz",
                        "lat": -9.53,
                        "lon": -77.53,
                        "activity": "proteccion_heladas",
                    },
                }
            ]
        },
    )

    thread_id: str = Field(
        min_length=1, max_length=128, pattern=THREAD_ID_PATTERN, description="Conversation id; reuse it to keep memory."
    )
    message: str = Field(min_length=1, max_length=4000, description="User message in natural language.")
    context: ChatContext | None = Field(default=None, description="Optional screen context (forecast, place, ...).")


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


class ThreadSummary(BaseModel):
    thread_id: str
    title: str = Field(description="First user message, truncated to 60 characters.")
    created_at: datetime
    updated_at: datetime
    message_count: int
    last_message_preview: str = Field(description="Start of the last agent answer.")


class ThreadList(BaseModel):
    threads: list[ThreadSummary]


class ThreadMessage(BaseModel):
    id: int
    created_at: datetime
    user_message: str
    ai_message: str
    tool_calls: list[ToolCall]
    latency_ms: float


class ThreadMessages(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]


class Health(BaseModel):
    status: str
    database: str
    model_api: str
