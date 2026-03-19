# SpeakBuddy TTS + STT Test Ortamı

TTS (Kokoro, RunPod GPU) + STT (Whisper, lokal CPU) simülasyonu. Çocuk uygulaması gibi bir demo frontend ile gerçek dünya testi yapabilirsiniz.

## Hızlı Başlangıç (Lokal)

### 1. Repo'yu klonla ve kur

```bash
git clone git@github.com:CemOlmez/whisper-runpod.git
cd whisper-runpod
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install httpx requests soundfile
```

### 2. Sunucuyu başlat

```bash
TTS_ENDPOINT_URL=https://hpv3exwugrj4hy.api.runpod.ai \
TTS_API_KEY=<RUNPOD_API_KEY> \
WHISPER_DEVICE=cpu \
WHISPER_MODEL_SIZE=base \
PORT=8001 \
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

### 3. Tarayıcıda aç

http://localhost:8001

İlk açılışta Whisper modeli indirilecek (~150MB, bir kere). Sonraki başlatmalar hızlı.

## Nasıl Çalışıyor

```
1. Kelime seç (Apple, Cat, Dog...)
2. 🔊 Listen → TTS RunPod'a gider → ses üretilir → oynar
3. 🎤 Record → Mikrofona söyle → Whisper lokal CPU'da tanır
4. Doğru mu yanlış mı gösterir
```

**Sol panel:** Çocuk dostu arayüz (kelime, emoji, dinle, kaydet)
**Sağ panel:** Developer verileri (TTS/STT latency, confidence, round trip, event log)

## Mimari

```
Tarayıcı
  ├── 🔊 Listen → /api/tts → [lokal proxy] → RunPod GPU (Kokoro TTS) → WAV ses
  └── 🎤 Record → /stt → [lokal Whisper CPU] → metin
```

- **TTS:** RunPod serverless GPU (Kokoro-82M)
- **STT:** Lokal CPU (faster-whisper, base model)
- **Frontend:** Statik HTML, framework yok

## Başkalarıyla Paylaşma (Cloudflare Tunnel)

Lokal sunucuyu internet'e açmak için:

```bash
# cloudflared indir (bir kere)
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /tmp/cloudflared
chmod +x /tmp/cloudflared

# Tunnel başlat
/tmp/cloudflared tunnel --url http://localhost:8001
```

Verilen `https://xxx.trycloudflare.com` linkini paylaş. Bilgisayarın açık olduğu sürece çalışır.

## API Endpoints

### `GET /ping`
Health check. 204 = başlatılıyor, 200 = hazır, 503 = hata.

### `GET /meta`
Model bilgileri.

### `POST /stt`
Multipart form:
- `audio`: WAV dosyası (zorunlu)
- `language`: dil kodu, ör. `en` (opsiyonel)
- `beam_size`: beam size (opsiyonel, default 5)
- `vocabulary_hint`: beklenen kelimeler (opsiyonel, doğruluk artırır)

### `POST /api/tts`
JSON body:
- `text`: metin (zorunlu)
- `voice`: ses, default `"default"` (opsiyonel)
- `speed`: hız, default 1.0 (opsiyonel)

Yanıt: WAV ses dosyası.

## Ortam Değişkenleri

| Değişken | Açıklama | Default |
|---|---|---|
| `PORT` | Sunucu portu | 8001 |
| `WHISPER_DEVICE` | `cpu` veya `cuda` | auto |
| `WHISPER_MODEL_SIZE` | `tiny`, `base`, `small`, `medium` | base |
| `TTS_ENDPOINT_URL` | RunPod TTS endpoint URL'i | - |
| `TTS_API_KEY` | RunPod API key | - |
| `DEFAULT_LANGUAGE` | Varsayılan dil | en |

## Not

- İlk TTS isteği RunPod cold start yüzünden yavaş olabilir (~3-5s, GPU durumuna göre daha uzun)
- Sonraki istekler ~1s
- RunPod worker 5 saniye boşta kalırsa kapanır, sonraki istekte tekrar cold start olur
- STT lokal çalışır, maliyet yok
