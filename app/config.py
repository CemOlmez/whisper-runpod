import os
from dataclasses import dataclass
from functools import lru_cache


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str
    host: str
    port: int
    port_health: int
    log_level: str

    # Whisper model settings
    whisper_model_size: str  # tiny, base, small, medium, large-v3
    whisper_device: str  # auto, cuda, cpu
    whisper_compute_type: str  # float16, int8, int8_float16, float32
    allow_cpu_fallback: bool

    # STT defaults
    default_language: str  # en, tr, etc. or empty for auto-detect
    default_beam_size: int
    vocabulary_hint: str  # comma-separated expected words for constrained recognition

    # Limits
    max_audio_duration_seconds: float
    request_timeout_seconds: float


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_name=os.getenv("APP_NAME", "whisper-runpod-stt"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        port_health=int(os.getenv("PORT_HEALTH", os.getenv("PORT", "8000"))),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "base"),
        whisper_device=os.getenv("WHISPER_DEVICE", "auto").strip().lower(),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "float32"),
        allow_cpu_fallback=_get_bool("ALLOW_CPU_FALLBACK", True),
        default_language=os.getenv("DEFAULT_LANGUAGE", "en"),
        default_beam_size=int(os.getenv("DEFAULT_BEAM_SIZE", "5")),
        vocabulary_hint=os.getenv("VOCABULARY_HINT", ""),
        max_audio_duration_seconds=float(os.getenv("MAX_AUDIO_DURATION_SECONDS", "30")),
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "25")),
    )
