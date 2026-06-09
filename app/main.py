import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.twilio_webhook import router as twilio_router
from app.routes.stream import router as stream_router
from app.routes.chat import router as chat_router

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("IVR Call Center starting up…")
    if settings.stt_provider.lower() == "whisper":
        from app.services.stt import _get_whisper_model_direct
        import asyncio
        logger.info("Pre-loading Whisper model on startup…")
        await asyncio.to_thread(_get_whisper_model_direct)
        logger.info("Whisper model ready.")
    elif settings.stt_provider.lower() == "omniasr":
        from app.services.stt import _get_omniasr_model
        import asyncio
        logger.info("Pre-loading omniASR model on startup…")
        await asyncio.to_thread(_get_omniasr_model)
        logger.info("omniASR model ready.")
    elif settings.stt_provider.lower() == "ethio-asr":
        from app.services.stt import _get_ethioasr_model
        import asyncio
        logger.info("Pre-loading EthioASR model on startup…")
        await asyncio.to_thread(_get_ethioasr_model)
        logger.info("EthioASR model ready.")
    yield
    logger.info("IVR Call Center shutting down…")


app = FastAPI(
    title="IVR Call Center",
    description="Phone → Twilio → FastAPI → STT → AI → OmniVoice TTS → stream audio",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(twilio_router, prefix="/twilio", tags=["Twilio"])
app.include_router(stream_router, prefix="/stream", tags=["Stream"])
app.include_router(chat_router,   prefix="/chat",   tags=["Chat"])


@app.get("/health")
async def health():
    return {"status": "ok"}
