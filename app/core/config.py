from functools import lru_cache # "least recently used cache; caches function results
from pathlib import Path

# pydantic: pendantic python
from pydantic import Field, SecretStr, field_validator # define defaults; store sensitive strings; custom validation logic
from pydantic_settings import BaseSettings, SettingsConfigDict # BaseSettings automatically loads variables from .env


# __file__: current file path
# Path: converts to Path object
# resolve: converts to absolute path
# parents[2]: move up three levels from the file
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Solana Smart Money Pipeline"
    environment: str = Field(default="development", validation_alias="ENVIRONMENT")          # validation_alias: can override default
    redis_url: str = Field(default="redis://localhost:6379/0", validation_alias="REDIS_URL")
    helius_webhook_secret: SecretStr = Field(
        default=SecretStr(""),
        validation_alias="HELIUS_WEBHOOK_SECRET",
    )
    model_path: Path = Field(default=PROJECT_ROOT / "models" / "anomaly_forest.joblib", validation_alias="MODEL_PATH")
    max_webhook_bytes: int = Field(
        default=2_000_000,
        ge=1_024,
        le=50_000_000,
        validation_alias="MAX_WEBHOOK_BYTES",
    )

    wallet_window_size: int = Field(default=20, ge=3, le=100)            # how many wallet-related events used for processing
    min_wallet_transactions: int = Field(default=3, ge=3, le=20)
    wallet_ttl_seconds: int = Field(default=86_400, ge=60)               # how long wallet-related cached data lives (24 hours)
    max_alerts: int = Field(default=200, ge=1, le=5_000)                 # max alerts to keep
    alert_ttl_seconds: int = Field(default=86_400, ge=60)                # how long an alert lives before expiring (24 hours)
    solana_default_fee_lamports: int = Field(default=5_000, ge=0)        # default Solana transaction fee in lamports (smallest unit of SOL)
    redis_socket_timeout_seconds: float = Field(default=5.0, gt=0)       # redis socket timeout
    redis_healthcheck_timeout_seconds: float = Field(default=1.5, gt=0)  # redis healthcheck timeout
    wallet_processing_concurrency: int = Field(default=32, ge=1, le=256) # number of allowed concurrent jobs
    max_transaction_events: int = Field(default=300, ge=10, le=10_000)   # maximum transaction events
    transaction_event_ttl_seconds: int = Field(default=3_600, ge=60)     # transaction event's time to live
    radar_ttl_seconds: int = Field(default=86_400, ge=60)                   
    max_radar_observations: int = Field(default=500, ge=1, le=10_000)

    # makes sure the redis_url string is valid
    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must start with redis:// or rediss://")
        return value

    # converts relative file paths to absolute ones
    @property
    def resolved_model_path(self) -> Path:
        if self.model_path.is_absolute():
            return self.model_path
        return PROJECT_ROOT / self.model_path

# optimisation function
# saves the output the first time it runs
# each time get_setting() is called, it returns the preloaded Settings object from memory
# doesn't have to re-read and validate env variables again
@lru_cache
def get_settings() -> Settings:
    return Settings()
