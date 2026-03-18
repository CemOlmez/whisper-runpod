from typing import Optional

from pydantic import BaseModel, Field


class STTResponse(BaseModel):
    success: bool = True
    text: str
    language: str
    confidence: float
    duration_seconds: float
    processing_ms: int
    segments: list


class MetaResponse(BaseModel):
    app_name: str
    version: str
    loaded: bool
    initializing: bool
    model_size: str
    device: str
    default_language: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
