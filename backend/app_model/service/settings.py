"""Runtime configuration, read from environment variables."""

from functools import lru_cache
from pathlib import Path

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    artifacts_dir: Path = Path(__file__).resolve().parents[1] / "artifacts"
    torch_threads: int = 4

    # Supabase Postgres through the IPv4 session pooler (the direct host is IPv6-only).
    database_host: str
    database_port: int = 5432
    database_name: str = "postgres"
    database_user: str
    database_password: SecretStr
    database_pool_size: int = 4

    @property
    def database_conninfo(self) -> str:
        return make_conninfo(
            host=self.database_host,
            port=self.database_port,
            dbname=self.database_name,
            user=self.database_user,
            password=self.database_password.get_secret_value(),
            sslmode="require",
            connect_timeout=10,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
