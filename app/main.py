import asyncio
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import get_settings
from app.health_state import health_state
from app.schemas import ErrorResponse, MetaResponse, STTResponse
from app.stt_service import STTError, STTService

settings = get_settings()


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("whisper_api")
    logger.setLevel(settings.log_level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.propagate = False
    return logger


logger = configure_logging()
service = STTService(settings=settings, logger=logger)


def log_event(event: str, **fields: object) -> None:
    logger.info(json.dumps({"event": event, **fields}, ensure_ascii=True))


@asynccontextmanager
async def lifespan(_: FastAPI):
    startup_begin = time.perf_counter()
    log_event(
        "app_lifespan_start",
        app_name=settings.app_name,
        version=settings.app_version,
        pid=os.getpid(),
    )

    try:
        startup_ms = await asyncio.to_thread(service.load)
        health_state.set_ready(startup_ms)
        log_event("worker_ready", startup_ms=startup_ms)
    except Exception as exc:
        health_state.set_failed(str(exc))
        log_event(
            "worker_startup_failed",
            error=str(exc),
            startup_ms=int((time.perf_counter() - startup_begin) * 1000),
        )
        raise

    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(error="validation_error", detail=str(exc), request_id=request_id).model_dump(),
    )


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id
    start = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception:
        log_event("request_failed_unhandled", request_id=request_id, path=request.url.path)
        raise

    duration_ms = int((time.perf_counter() - start) * 1000)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Processing-Time"] = str(duration_ms)
    return response


@app.get("/ping")
async def ping() -> Response:
    if health_state.initializing:
        return Response(status_code=204)
    if health_state.ready:
        return Response(status_code=200)
    return Response(status_code=503)


@app.get("/meta", response_model=MetaResponse)
async def meta() -> MetaResponse:
    return MetaResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        loaded=service.loaded,
        initializing=health_state.initializing,
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        default_language=settings.default_language,
    )


@app.post("/stt", response_model=STTResponse)
async def stt(
    request: Request,
    audio: UploadFile = File(...),
    language: str = Form(default=""),
    beam_size: int = Form(default=0),
    vocabulary_hint: str = Form(default=""),
):
    request_id = request.state.request_id
    req_t0 = time.perf_counter()
    log_event("request_received", request_id=request_id, path="/stt")

    if not service.loaded or not health_state.ready:
        raise HTTPException(status_code=503, detail="Service initializing")

    # Read audio file
    try:
        audio_bytes = await audio.read()
        audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid audio file: {exc}")

    # Convert stereo to mono
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)

    # Resample to 16kHz if needed (Whisper expects 16kHz)
    if sample_rate != 16000:
        duration = len(audio_data) / sample_rate
        new_length = int(duration * 16000)
        audio_data = np.interp(
            np.linspace(0, len(audio_data) - 1, new_length),
            np.arange(len(audio_data)),
            audio_data,
        ).astype(np.float32)

    # Check duration
    duration_s = len(audio_data) / 16000
    if duration_s > settings.max_audio_duration_seconds:
        raise HTTPException(
            status_code=413,
            detail=f"Audio too long: {duration_s:.1f}s (max {settings.max_audio_duration_seconds}s)",
        )

    # Resolve defaults
    lang = language or settings.default_language
    bs = beam_size if beam_size > 0 else settings.default_beam_size
    hint = vocabulary_hint or settings.vocabulary_hint

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                service.transcribe,
                audio_data,
                lang,
                bs,
                hint,
                request_id,
            ),
            timeout=settings.request_timeout_seconds,
        )
    except asyncio.TimeoutError:
        log_event("request_timeout", request_id=request_id)
        raise HTTPException(status_code=504, detail="Transcription timeout")
    except STTError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    total_ms = int((time.perf_counter() - req_t0) * 1000)
    log_event(
        "request_complete",
        request_id=request_id,
        total_ms=total_ms,
        text_length=len(result.text),
    )

    return STTResponse(
        success=True,
        text=result.text,
        language=result.language,
        confidence=result.confidence,
        duration_seconds=result.duration_seconds,
        processing_ms=total_ms,
        segments=result.segments,
    )


# TTS proxy — forwards to RunPod so the frontend doesn't expose the API key
class TTSProxyRequest(BaseModel):
    text: str
    voice: str = "default"
    speed: float = 1.0


@app.post("/api/tts")
async def tts_proxy(payload: TTSProxyRequest):
    tts_url = os.getenv("TTS_ENDPOINT_URL", "")
    tts_api_key = os.getenv("TTS_API_KEY", "")

    if not tts_url:
        raise HTTPException(status_code=500, detail="TTS_ENDPOINT_URL not configured")

    body = {
        "text": payload.text,
        "voice": payload.voice,
        "speed": payload.speed,
        "format": "wav",
        "split_long_text": True,
        "max_chars_per_chunk": 180,
    }
    headers = {"Content-Type": "application/json"}
    if tts_api_key:
        headers["Authorization"] = f"Bearer {tts_api_key}"

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(f"{tts_url.rstrip('/')}/tts", json=body, headers=headers)
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="TTS endpoint timeout")

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"TTS error: {resp.text[:200]}")

    return Response(content=resp.content, media_type="audio/wav")


# Serve frontend
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port, log_level=settings.log_level.lower())
