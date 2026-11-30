"""Application configuration loaded from environment variables / backend/.env."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RF Signal Intelligence API"
    app_env: str = "development"  # "production" disables /docs and enforces stricter checks
    api_prefix: str = "/api"
    host: str = "127.0.0.1"  # bind address for `python -m app`; 0.0.0.0 exposes it on the LAN
    port: int = Field(default=8000, ge=1, le=65535)
    reload: bool = False

    database_url: str = "sqlite:///./storage/rf_signal.db"
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    # Development convenience: also accept http://localhost:<any port> / 127.0.0.1:<any port>.
    # Ignored (forced off) when APP_ENV=production.
    cors_allow_localhost_any_port: bool = True

    dataset_dir: Path = Path("./storage/datasets")
    model_dir: Path = Path("./storage/models")
    # Ingested datasets are cached here as memory-mappable .npy arrays.
    processed_dir: Path = Path("./storage/processed")
    # Real dataset frames exported by scripts/prepare_samples.py for upload testing.
    samples_dir: Path = Path("./storage/samples")
    # Temporary spool directory for multipart uploads (files are processed in memory and
    # never kept; large parts are spooled here by the server and deleted automatically).
    upload_dir: Path = Path("./storage/uploads")
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    # Whole-dataset uploads (RML2016.10a_dict.pkl is ~640 MB); streamed to disk, never held in memory.
    max_dataset_upload_bytes: int = Field(default=2 * 1024**3, ge=1024 * 1024)
    radioml_url: str = "https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2"

    # --- security ---------------------------------------------------------------
    # Optional shared secret for state-changing endpoints (header X-API-Key). Unset = disabled.
    api_key: SecretStr | None = None
    rate_limit_enabled: bool = True
    rate_limit_inference_per_minute: int = Field(default=120, ge=1)
    rate_limit_heavy_per_minute: int = Field(default=10, ge=1)
    max_json_body_bytes: int = Field(default=1 * 1024 * 1024, ge=1024)
    # Whole multipart request (file + form fields); defaults to max_upload_bytes + 1 MB.
    max_upload_body_bytes: int | None = Field(default=None, ge=1024)

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def upload_body_limit(self) -> int:
        return self.max_upload_body_bytes or self.max_upload_bytes + 1024 * 1024

    @property
    def cors_origin_regex(self) -> str | None:
        if self.is_production or not self.cors_allow_localhost_any_port:
            return None
        return r"^https?://(localhost|127\.0\.0\.1)(:\d{1,5})?$"

    @field_validator("api_key", mode="before")
    @classmethod
    def empty_key_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def production_guards(self) -> "Settings":
        if self.is_production:
            if any(o == "*" for o in self.cors_origins):
                raise ValueError("CORS_ORIGINS must not contain '*' in production")
            if self.api_key is None:
                raise ValueError("API_KEY must be set when APP_ENV=production")
            if len(self.api_key.get_secret_value()) < 24:
                raise ValueError("API_KEY must be at least 24 characters in production")
        return self

    @field_validator("dataset_dir", "model_dir", "processed_dir", "samples_dir", "upload_dir", mode="after")
    @classmethod
    def resolve_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else (BACKEND_DIR / value).resolve()

    @field_validator("database_url", mode="after")
    @classmethod
    def resolve_sqlite_path(cls, value: str) -> str:
        """Resolve relative SQLite paths against backend/ rather than the CWD."""
        prefix = "sqlite:///"
        if value.startswith(prefix):
            raw = value[len(prefix):]
            if raw and raw != ":memory:" and not Path(raw).is_absolute():
                return prefix + (BACKEND_DIR / raw).resolve().as_posix()
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
