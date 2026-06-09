"""
OmniVoice TTS service.

Sends text to the OmniVoice TTS API and returns raw PCM audio bytes
(16-bit, mono, 8 kHz) ready to be encoded as mulaw for Twilio.
"""

import io
import logging
import wave
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


async def synthesize_speech(text: str) -> bytes:
    """
    Call OmniVoice TTS and return 16-bit PCM audio at 8 kHz mono.

    Args:
        text: The assistant reply to be spoken.

    Returns:
        Raw PCM bytes (int16, 8 kHz, mono).
    """
    payload: dict[str, Any] = {
        "text": text,
        "voice_id": settings.omnivoice_voice_id,
        "sample_rate": settings.omnivoice_sample_rate,
        "format": settings.omnivoice_audio_format,
    }

    headers = {
        "Authorization": f"Bearer {settings.omnivoice_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            settings.omnivoice_api_url,
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        audio_bytes = resp.content

    # OmniVoice may return WAV or raw PCM depending on the format parameter.
    pcm = _extract_pcm(audio_bytes)
    logger.debug("TTS produced %d PCM bytes for: %.60s…", len(pcm), text)
    return pcm


def _extract_pcm(audio_bytes: bytes) -> bytes:
    """
    If *audio_bytes* is a WAV file, strip the header and return raw PCM.
    Otherwise assume the bytes are already raw PCM and return as-is.
    """
    if audio_bytes[:4] == b"RIFF":
        buf = io.BytesIO(audio_bytes)
        with wave.open(buf, "rb") as wf:
            return wf.readframes(wf.getnframes())
    return audio_bytes
