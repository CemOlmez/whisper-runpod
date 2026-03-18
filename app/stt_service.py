import json
import logging
import time
from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel

from app.config import Settings


class STTError(Exception):
    pass


@dataclass
class TranscriptionResult:
    text: str
    language: str
    confidence: float
    duration_seconds: float
    segments: list


class STTService:
    def __init__(self, settings: Settings, logger: logging.Logger) -> None:
        self.settings = settings
        self.logger = logger
        self.model: WhisperModel | None = None
        self.loaded = False

    def load(self) -> int:
        startup_t0 = time.perf_counter()

        # Resolve device
        device = self.settings.whisper_device
        compute_type = self.settings.whisper_compute_type

        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        if device == "cpu":
            compute_type = "float32"

        self._log(
            "startup_begin",
            model_size=self.settings.whisper_model_size,
            device=device,
            compute_type=compute_type,
        )

        model_t0 = time.perf_counter()
        self.model = WhisperModel(
            self.settings.whisper_model_size,
            device=device,
            compute_type=compute_type,
        )
        model_ms = int((time.perf_counter() - model_t0) * 1000)

        # Warm-up inference
        warmup_t0 = time.perf_counter()
        try:
            dummy_audio = np.zeros(16000, dtype=np.float32)  # 1 second of silence
            segments, _ = self.model.transcribe(dummy_audio, beam_size=1)
            for _ in segments:
                pass
        except Exception:
            pass
        warmup_ms = int((time.perf_counter() - warmup_t0) * 1000)

        self.loaded = True
        total_ms = int((time.perf_counter() - startup_t0) * 1000)
        self._log(
            "startup_complete",
            startup_ms=total_ms,
            model_init_ms=model_ms,
            warmup_ms=warmup_ms,
        )
        return total_ms

    def transcribe(
        self,
        audio: np.ndarray,
        language: str,
        beam_size: int,
        vocabulary_hint: str,
        request_id: str,
    ) -> TranscriptionResult:
        if not self.loaded or not self.model:
            raise STTError("Model not initialized")

        # Build transcribe kwargs
        kwargs = {"beam_size": beam_size}

        if language:
            kwargs["language"] = language

        # Vocabulary hint helps with kids' constrained vocabulary
        if vocabulary_hint:
            kwargs["initial_prompt"] = vocabulary_hint

        self._log("transcribe_start", request_id=request_id, audio_samples=len(audio))

        t0 = time.perf_counter()
        segments_gen, info = self.model.transcribe(audio, **kwargs)

        result_segments = []
        full_text_parts = []
        for segment in segments_gen:
            result_segments.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text.strip(),
                "avg_logprob": round(segment.avg_logprob, 4),
            })
            full_text_parts.append(segment.text.strip())

        transcribe_ms = int((time.perf_counter() - t0) * 1000)
        full_text = " ".join(full_text_parts).strip()

        avg_confidence = 0.0
        if result_segments:
            avg_logprob = sum(s["avg_logprob"] for s in result_segments) / len(result_segments)
            avg_confidence = round(min(1.0, max(0.0, 1.0 + avg_logprob)), 4)

        self._log(
            "transcribe_end",
            request_id=request_id,
            transcribe_ms=transcribe_ms,
            text_length=len(full_text),
            segments=len(result_segments),
            language=info.language,
            confidence=avg_confidence,
        )

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            confidence=avg_confidence,
            duration_seconds=round(info.duration, 3),
            segments=result_segments,
        )

    def _log(self, event: str, **fields: object) -> None:
        payload = {"event": event, **fields}
        self.logger.info(json.dumps(payload, ensure_ascii=True))
