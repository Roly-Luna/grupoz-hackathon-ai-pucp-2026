"""Runtime configuration, read from environment variables."""

from functools import lru_cache
from pathlib import Path

from psycopg.conninfo import make_conninfo
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Service settings.

    Attributes:
        bundle_dir: Folder with the model artifacts (``static.npz``, ``manifest.json``, ``unets/``, ``linear/``);
            env ``BUNDLE_DIR`` or ``API_BUNDLE_DIR``.
        torch_threads: CPU threads used by PyTorch (env ``TORCH_THREADS``).
        database_host: Host of the Supabase session pooler (IPv4; the direct host is IPv6-only); without host, user
            and password the service runs without storage and ``POST /v1/forecasts`` answers 503.
        database_port: Port of the database.
        database_name: Database name.
        database_user: Database user (``postgres.<project-ref>`` on Supabase).
        database_password: Database password.
        database_pool_size: Maximum number of pooled connections.
        cors_origins: Comma-separated origins allowed to call the API from a browser (env ``CORS_ORIGINS``), e.g.
            ``http://localhost:5173,https://app.example.org``; ``*`` allows any origin and empty disables CORS.
    """

    model_config = SettingsConfigDict(extra="ignore")

    bundle_dir: Path = Field(default=APP_ROOT / "artifacts",
                             validation_alias=AliasChoices("bundle_dir", "api_bundle_dir"))
    torch_threads: int = Field(default=4, ge=1)

    database_host: str | None = None
    database_port: int = 5432
    database_name: str = "postgres"
    database_user: str | None = None
    database_password: SecretStr | None = None
    database_pool_size: int = Field(default=4, ge=1)

    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        """Split ``cors_origins`` into origins.

        Returns:
            The origins without blanks; empty when CORS is disabled.
        """
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def database_conninfo(self) -> str | None:
        """Build the libpq connection string (TLS required).

        Returns:
            The connection string, or None when host, user or password is missing.
        """
        if self.database_host is None or self.database_user is None or self.database_password is None:
            return None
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
    """Read the settings once per process.

    Returns:
        The settings.
    """
    return Settings()
