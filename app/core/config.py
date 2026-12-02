from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RAG Evaluation System"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./rag_eval.db"
    upload_dir: str = "./storage/uploads"
    max_upload_mb: int = 20
    chunk_size: int = 800
    chunk_overlap: int = 120
    default_top_k: int = 5

    # Inter-Service Authentication (Orchestrator to P01)
    service_token: str = Field(
        default="dev_secret_token_123",
        validation_alias=AliasChoices(
            "SERVICE_TOKEN",
            "EVALFORGE_SERVICE_TOKEN",
            "P01_SERVICE_TOKEN",
            "SERVICE_SECRET_TOKEN",
        ),
    )

    # Project 02 Verification Service Integration
    verification_service_url: str = "http://localhost:8001"
    verification_timeout_seconds: float = 30.0
    verification_max_retries: int = 2
    verification_enabled: bool = False
    verification_service_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "VERIFICATION_SERVICE_TOKEN",
            "P02_SERVICE_TOKEN",
        ),
    )

    @property
    def p02_token(self) -> str:
        return self.verification_service_token or self.service_token

    @model_validator(mode="after")
    def validate_production_credentials(self) -> "Settings":
        if (self.app_env or "").strip().lower() == "production":
            insecure_defaults = {"dev_secret_token_123", "default_secret", "secret", "password"}
            if (self.service_token or "").strip() in insecure_defaults:
                raise ValueError(
                    "Insecure production configuration: service_token must be configured with a cryptographically secure value in production mode"
                )
            if self.verification_service_token and self.verification_service_token.strip() in insecure_defaults:
                raise ValueError(
                    "Insecure production configuration: verification_service_token must not use development fallback values in production mode"
                )
        return self

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
