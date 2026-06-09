"""
WebSocket stream route.

Twilio Media Streams sends mulaw-encoded audio frames as JSON messages.
This route:
  1. Receives audio chunks from the caller.
  2. Accumulates frames until silence / end-of-utterance.
  3. Sends audio to the STT service.
  4. Sends the transcript to the AI bot.
  5. Streams the AI reply through OmniVoice TTS.
  6. Pushes the resulting WAV frames back over the WebSocket to Twilio.
"""

import asyncio
import base64
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.stt import transcribe_audio
from app.services.ai_bot import get_ai_response
from app.services.tts import synthesize_speech
from app.utils.audio import mulaw_to_pcm, pcm_to_mulaw, build_twilio_media_message

logger = logging.getLogger(__name__)
router = APIRouter()

# How many silent 20-ms frames (≈160 mulaw bytes each) before we treat the
# utterance as finished and send it to STT.
SILENCE_FRAME_THRESHOLD = 25   # ~500 ms


@router.websocket("/ws")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established with Twilio")

    stream_sid: str = ""
    audio_buffer: list[bytes] = []
    silence_counter: int = 0

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                stream_sid = msg["start"]["streamSid"]
                logger.info("Stream started: %s", stream_sid)

            elif event == "media":
                payload = msg["media"]["payload"]
                mulaw_bytes = base64.b64decode(payload)

                # Simple VAD: frames shorter than expected → treat as silence
                if len(mulaw_bytes) < 100:
                    silence_counter += 1
                else:
                    silence_counter = 0
                    audio_buffer.append(mulaw_bytes)

                if silence_counter >= SILENCE_FRAME_THRESHOLD and audio_buffer:
                    silence_counter = 0
                    raw_audio = b"".join(audio_buffer)
                    audio_buffer = []
                    asyncio.create_task(
                        _handle_utterance(websocket, stream_sid, raw_audio)
                    )

            elif event == "stop":
                logger.info("Stream stopped: %s", stream_sid)
                # Handle any remaining audio
                if audio_buffer:
                    raw_audio = b"".join(audio_buffer)
                    audio_buffer = []
                    await _handle_utterance(websocket, stream_sid, raw_audio)
                break

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected (stream %s)", stream_sid)
    except Exception as exc:
        logger.exception("Unexpected error in media stream: %s", exc)
    finally:
        logger.info("Media stream handler exiting for %s", stream_sid)


async def _handle_utterance(websocket: WebSocket, stream_sid: str, mulaw_audio: bytes):
    """
    Full pipeline for one caller utterance:
      mulaw audio → STT → AI → TTS → send frames back to Twilio.
    """
    try:
        # 1. Convert mulaw → PCM for STT
        pcm_audio = mulaw_to_pcm(mulaw_audio)

        # 2. Speech-to-Text
        transcript = await transcribe_audio(pcm_audio)
        if not transcript:
            logger.debug("Empty transcript – skipping")
            return
        logger.info("Transcript: %s", transcript)

        # 3. AI bot
        ai_reply = await get_ai_response(transcript)
        logger.info("AI reply: %s", ai_reply)

        # 4. TTS → PCM bytes
        tts_pcm = await synthesize_speech(ai_reply)

        # 5. Convert PCM → mulaw and stream back to Twilio in 20-ms chunks
        tts_mulaw = pcm_to_mulaw(tts_pcm)
        chunk_size = 160  # 20 ms @ 8 kHz mulaw
        for i in range(0, len(tts_mulaw), chunk_size):
            chunk = tts_mulaw[i : i + chunk_size]
            media_msg = build_twilio_media_message(stream_sid, chunk)
            await websocket.send_text(json.dumps(media_msg))

    except Exception as exc:
        logger.exception("Error handling utterance: %s", exc)
