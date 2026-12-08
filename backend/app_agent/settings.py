"""Runtime configuration, read from environment variables (.env)."""

from functools import lru_cache

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    # LLM in "<provider>:<model>" format; the provider key (e.g. GOOGLE_API_KEY) is read by LangChain.
    agent_model: str = "google_genai:gemini-3.5-flash-lite"
    model_api_url: str = "http://localhost:8000"
    model_api_timeout_seconds: float = 120
    # Seconds between ": ping" comments of /v1/chat/stream while the agent is quiet (keeps proxies from timing out).
    stream_ping_seconds: float = 15

    # Postgres (the `db` container of docker/docker-compose.yaml).
    database_host: str
    database_port: int = 5432
    database_name: str = "postgres"
    database_user: str
    database_password: SecretStr
    database_pool_size: int = 4
    # "prefer" uses TLS when the server offers it; docker compose sets "disable" for its Postgres container.
    database_sslmode: str = "prefer"

    @property
    def database_conninfo(self) -> str:
        return make_conninfo(
            host=self.database_host,
            port=self.database_port,
            dbname=self.database_name,
            user=self.database_user,
            password=self.database_password.get_secret_value(),
            sslmode=self.database_sslmode,
            connect_timeout=10,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
