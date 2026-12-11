from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    # Phase 1 - Ollama configuration
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "llama3.2:1b"
    OLLAMA_TIMEOUT: int = 120

    # Phase 2 - Kafka configuration
    KAFKA_BOOTSTRAP_SERVERS: str = "localhost:9092"
    KAFKA_TOPIC_INTERACTIONS: str = "interaction.events"
    KAFKA_CONSUMER_GROUP: str = "behavior-analyzer"
    KAFKA_ENABLED: bool = True

    # Phase 2 - Local SQLite Database
    SQLITE_DB_PATH: str = "data/user.db"

    # Phase 2 - Scoring Weights & Decay
    INTEREST_FREQUENCY_WEIGHT: float = 0.35
    INTEREST_RECENCY_WEIGHT: float = 0.35
    INTEREST_ENGAGEMENT_WEIGHT: float = 0.20
    INTEREST_FEEDBACK_WEIGHT: float = 0.10
    INTEREST_DECAY_RATE: float = 0.95

    # Phase 3 - Gemini API Configuration
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TIMEOUT: int = 60
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

    # Phase 3 - Model Router Thresholds & Policies
    LOCAL_MIN_SUITABILITY: float = 0.70
    LOCAL_MIN_CONFIDENCE: float = 0.65
    LOCAL_MAX_CONTEXT_CHARS: int = 6000
    ROUTER_FALLBACK_TO_LOCAL: bool = True

    # Phase 4 - Memory & Personalization
    MEMORY_RELEVANCE_THRESHOLD: float = 0.40
    MEMORY_TOP_K: int = 5
    MEMORY_RELEVANCE_TOPIC_WEIGHT: float = 0.35
    MEMORY_RELEVANCE_IMPORTANCE_WEIGHT: float = 0.25
    MEMORY_RELEVANCE_CONFIDENCE_WEIGHT: float = 0.25
    MEMORY_RELEVANCE_RECENCY_WEIGHT: float = 0.15

    # Phase 5 - Cloud GPU & Google Drive Sync
    GOOGLE_DRIVE_SYNC_DIR: str = "data/google_drive_sync"

    # Google Cloud Storage (GCS) Sync (15-Day Cadence & 60-Day Training)
    GCS_BUCKET_NAME: str | None = None
    GCS_PREFIX: str = "own-ai"
    GOOGLE_APPLICATION_CREDENTIALS: str | None = None
    CLOUD_SYNC_INTERVAL_DAYS: int = 15
    CLOUD_TRAIN_INTERVAL_DAYS: int = 60
    CLOUD_SYNC_USER_ID: str = "local_user"

    # Authentication & Google OAuth (Gmail Sign-In)
    GOOGLE_CLIENT_ID: str | None = None
    AUTH_SECRET_KEY: str = "own-ai-dev-secret-change-in-prod"

    # Load from .env file if present
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_db_path(self) -> Path:
        p = Path(self.SQLITE_DB_PATH)
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p

    @property
    def resolved_google_drive_sync_dir(self) -> Path:
        p = Path(self.GOOGLE_DRIVE_SYNC_DIR)
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p


settings = Settings()
