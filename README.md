# Whisper STT for RunPod / Local

Speech-to-Text service using faster-whisper. Runs locally on CPU or on RunPod with GPU.

## Local run (CPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: WHISPER_DEVICE=cpu, WHISPER_MODEL_SIZE=base

set -a; source .env; set +a
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

## RunPod (GPU)

```bash
docker build -t whisper-runpod-stt:latest .
docker push <registry>/whisper-runpod-stt:latest
# Create RunPod endpoint pointing to this image
# Set WHISPER_DEVICE=cuda, WHISPER_COMPUTE_TYPE=float16
```

## API

### `GET /ping`
Health check. 204 = initializing, 200 = ready, 503 = failed.

### `GET /meta`
Returns model info.

### `POST /stt`
Multipart form upload:
- `audio`: WAV/MP3 file (required)
- `language`: language code, e.g. `en` (optional, default from env)
- `beam_size`: beam size (optional, default 5)
- `vocabulary_hint`: expected words hint (optional, helps accuracy for kids)

Response:
```json
{
  "success": true,
  "text": "apple",
  "language": "en",
  "confidence": 0.92,
  "duration_seconds": 1.5,
  "processing_ms": 340,
  "segments": [...]
}
```

## Test with TTS audio

```bash
# Get audio from TTS
curl -X POST http://tts-endpoint/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Apple","voice":"default","speed":1.0,"format":"wav"}' \
  --output test.wav

# Send to STT
curl -X POST http://localhost:8001/stt \
  -F 'audio=@test.wav' \
  -F 'language=en' \
  -F 'vocabulary_hint=apple,banana,cat,dog'
```
