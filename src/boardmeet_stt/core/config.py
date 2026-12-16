from pathlib import Path
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Board Meeting Transcription Engine (Sarvam Saaras + Pyannote 3.1)"
    APP_ENV: str = "development"
    DEBUG: bool = True

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8001
    # Explicit allowed origins; wildcards ('*') are forbidden when APP_ENV=production
    CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ]

    # Gateway / Service-to-Service Auth & Multi-Tenant Context
    REQUIRE_SERVICE_AUTH: bool = False
    SERVICE_AUTH_SECRET: str | None = None
    SERVICE_AUTH_HEADER: str = "X-Service-Token"
    JWT_SECRET_KEY: str | None = None
    JWT_ALGORITHM: str = "HS256"
    JWT_ISSUER: str | None = None
    JWT_AUDIENCE: str | None = None
    WS_TICKET_SECRET: str | None = None
    WS_TICKET_TTL_SEC: int = 60
    ENFORCE_WS_ORIGIN: bool = False
    ALLOW_OVERWRITE_COMPLETED: bool = False
    DEFAULT_ORG_ID: str = "default"

    # WebSocket & Worker Resource / DoS Limits
    MAX_WS_FRAME_BYTES: int = 262144
    WS_IDLE_TIMEOUT_SEC: float = 300.0
    MAX_AUDIO_QUEUE_FRAMES: int = 500
    MAX_LIVE_WORDS_IN_MEMORY: int = 1000
    MAX_CONCURRENT_DIARIZATIONS: int = 1

    MONGO_URI: str = Field(
        default="mongodb://localhost:27017",
        validation_alias=AliasChoices("MONGO_URI", "MONGODB_URI"),
    )
    MONGO_DB_NAME: str = "board_meeting_stt_db"

    STT_PROVIDER: str = "mock"
    SARVAM_ENDPOINT_URL: Optional[str] = None
    SARVAM_API_KEY: Optional[str] = None
    SARVAM_MODEL: str = "saaras:v4"
    SARVAM_MODE: str = "codemix"
    SARVAM_LANGUAGE_CODE: str = "hi-IN"
    SARVAM_AWS_REGION: str = "ap-south-1"
    SARVAM_SAGEMAKER_ENDPOINT_NAME: str = "sarvam-saaras-v3"

    HF_TOKEN: Optional[str] = None
    PYANNOTE_EMBEDDING_MODEL: str = Field(
        default="pyannote/wespeaker-voxceleb-resnet34-LM",
        validation_alias=AliasChoices("EMBEDDING_MODEL", "PYANNOTE_EMBEDDING_MODEL"),
    )

    AUDIO_TEMP_DIR: Path = BASE_DIR / "storage/temp_audio"
    EXPORTS_DIR: Path = BASE_DIR / "storage/exports"
    AUDIO_SAMPLE_RATE: int = 16000
    AUDIO_CHANNELS: int = 1
    AUDIO_SAMPLE_WIDTH: int = 2

    COSINE_SIMILARITY_THRESHOLD: float = 0.75
    # Calibrated for pyannote/wespeaker-voxceleb-resnet34-LM (256-dim cosine loss):
    # cross-speaker scores cluster around 0.00-0.25, while same-speaker noisy/short
    # boardroom turns reliably score >= 0.52 (older pyannote/embedding used ~0.45).
    PYANNOTE_SIMILARITY_THRESHOLD: float = 0.52
    # Diarization clustering & single-speaker over-segmentation / interjection controls
    DIARIZATION_CLUSTERING_THRESHOLD: Optional[float] = 0.74
    DIARIZATION_MIN_DURATION_OFF: Optional[float] = 0.25
    DIARIZATION_MIN_CLUSTER_SIZE: Optional[int] = None
    CLUSTER_MERGE_SIMILARITY_THRESHOLD: float = 0.70
    MIN_TURN_REFINE_SEC: float = 0.60
    MERGE_GAP_THRESHOLD_SEC: float = 0.75
    VAD_FRAME_DURATION_MS: int = 30
    CLEANUP_AUTO_WIPE: bool = True

    def validate_security_config(self) -> None:
        """Fail fast in production when insecure defaults or missing secrets are supplied."""
        if self.APP_ENV.lower() != "production":
            return

        if any(origin.strip() == "*" for origin in self.CORS_ORIGINS):
            raise ValueError("CORS_ORIGINS must not contain '*' when APP_ENV=production.")

        if not self.REQUIRE_SERVICE_AUTH:
            raise ValueError("REQUIRE_SERVICE_AUTH must be True when APP_ENV=production.")

        has_service_secret = bool(self.SERVICE_AUTH_SECRET and len(self.SERVICE_AUTH_SECRET.strip()) >= 16)
        has_jwt_secret = bool(self.JWT_SECRET_KEY and len(self.JWT_SECRET_KEY.strip()) >= 16)
        if not (has_service_secret or has_jwt_secret):
            raise ValueError(
                "Configure SERVICE_AUTH_SECRET or JWT_SECRET_KEY (>= 16 chars) when APP_ENV=production."
            )

    def model_post_init(self, __context) -> None:
        self.validate_security_config()
        self.AUDIO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
