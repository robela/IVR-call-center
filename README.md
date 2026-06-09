# IVR Call Center

Real-time AI-powered IVR system built with FastAPI.

```
Caller → Twilio → FastAPI webhook → STT → Hepassit AI → OmniVoice TTS → stream WAV back
```

## Project layout

```
app/
├── main.py              FastAPI entry point
├── config.py            All settings (loaded from .env)
├── routes/
│   ├── twilio_webhook.py  POST /twilio/voice  – returns TwiML
│   └── stream.py          WS  /stream/ws      – bi-directional media stream
├── services/
│   ├── stt.py             Speech-to-Text (Deepgram / AssemblyAI / Google / Whisper)
│   ├── ai_bot.py          Hepassit AI API
│   └── tts.py             OmniVoice TTS
└── utils/
    └── audio.py           mulaw ↔ PCM helpers
tests/
└── test_main.py
```

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.template .env
# Edit .env with your API keys
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

### 4. Expose to the internet (development)

```bash
ngrok http 8000
```

Copy the HTTPS URL and set it as your Twilio voice webhook:  
`https://<ngrok-id>.ngrok.io/twilio/voice`

### 5. Run tests

```bash
pytest
```

## Docker

```bash
docker compose up --build
```

## STT provider selection

Set `STT_PROVIDER` in `.env`:

| Value        | Notes |
|---|---|
| `deepgram`   | Recommended – fastest for telephony |
| `assemblyai` | Accurate, async poll |
| `google`     | Requires service-account JSON |
| `whisper`    | Local – no API key needed |

Uncomment the matching line in `requirements.txt` before installing.

## Architecture

```
          ┌──────────┐
  Caller  │  Twilio  │  PSTN
──────────►  /voice  │  POST → TwiML <Stream url="wss://…/stream/ws">
          └────┬─────┘
               │ WebSocket (mulaw frames)
          ┌────▼──────────────────────────────────────┐
          │  FastAPI  /stream/ws                       │
          │  1. Buffer mulaw frames                    │
          │  2. Silence detection → flush utterance    │
          │  3. mulaw → PCM                            │
          │  4. PCM → STT → transcript                 │
          │  5. transcript → Hepassit AI → reply text  │
          │  6. reply text → OmniVoice TTS → PCM       │
          │  7. PCM → mulaw → send frames back         │
          └───────────────────────────────────────────┘
```
