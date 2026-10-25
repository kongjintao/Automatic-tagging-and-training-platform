from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_SECRET_KEY = "change_me_to_a_long_random_secret"
LOCAL_ENVS = {"local", "dev", "development", "test"}


class Settings(BaseSettings):
    app_name: str = "VisionTrain Studio"
    app_env: str = "local"
    secret_key: str = Field(default=DEFAULT_SECRET_KEY, min_length=8)
    access_token_expire_minutes: int = 1440
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    database_url: str = "mysql+pymysql://root:password@127.0.0.1:3306/vision_train?charset=utf8mb4"
    redis_url: str = "redis://127.0.0.1:6379/0"
    celery_broker_url: str = "redis://127.0.0.1:6379/1"
    celery_result_backend: str = "redis://127.0.0.1:6379/2"

    storage_root: Path = Path("storage")
    deepseek_api_key: str | None = None
    deepseek_model: str = "deepseek-v4-flash"
    deepseek_base_url: str = "https://api.deepseek.com"

    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_storage_root(self) -> Path:
        root = self.storage_root
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[3] / root
        return root.resolve()

    @property
    def is_local_env(self) -> bool:
        return self.app_env.lower() in LOCAL_ENVS

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def validate_runtime_security(self) -> None:
        if self.is_local_env:
            return
        if self.secret_key == DEFAULT_SECRET_KEY:
            raise RuntimeError("SECRET_KEY must be changed when APP_ENV is not local")
        if "*" in self.cors_origin_list:
            raise RuntimeError("CORS_ORIGINS cannot contain * when APP_ENV is not local")


@lru_cache
def get_settings() -> Settings:
    return Settings()
