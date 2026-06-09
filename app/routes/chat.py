"""
Web chat routes.

GET  /chat/         → serves the voice chat UI (index.html)
POST /chat/voice    → accepts an audio upload, runs STT → AI, returns JSON
"""

import logging
import os
import pathlib
import subprocess
import tempfile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from app.services.ai_bot import get_ai_response
from app.services.stt import transcribe_file

logger = logging.getLogger(__name__)
router = APIRouter()

_HTML = pathlib.Path(__file__).parent.parent / "static" / "index.html"


def _to_wav_16k(src: str) -> str:
    """Convert any audio file to 16 kHz mono WAV using ffmpeg. Returns new tmp path."""
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
        capture_output=True,
    )
    if result.returncode != 0:
        os.unlink(wav_path)
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr.decode()}")
    return wav_path


@router.get("/", response_class=HTMLResponse)
async def chat_page():
    return HTMLResponse(content=_HTML.read_text(encoding="utf-8"))


@router.post("/voice")
async def chat_voice(
    audio: UploadFile = File(...),
    session_id: str = Form(default="web-default"),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    suffix = pathlib.Path(audio.filename or "audio.webm").suffix or ".webm"

    # Save original upload, convert to clean 16 kHz mono WAV for Whisper
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    wav_path = None
    try:
        os.write(tmp_fd, audio_bytes)
        os.close(tmp_fd)

        wav_path = _to_wav_16k(tmp_path)
        wav_size = os.path.getsize(wav_path)
        logger.info("Audio: original=%d bytes, wav=%d bytes", len(audio_bytes), wav_size)

        if wav_size < 4096:
            logger.warning("WAV file too small (%d bytes) — mic may not be capturing audio", wav_size)
            return {"transcript": "", "reply": ""}

        # Save a copy for debugging — overwritten on each request
        import shutil
        shutil.copy(wav_path, "/tmp/last_audio.wav")
        logger.info("Saved debug copy to /tmp/last_audio.wav")

        transcript = await transcribe_file(wav_path)
    except Exception as exc:
        logger.exception("STT failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"STT error: {exc}")
    finally:
        os.unlink(tmp_path)
        if wav_path and os.path.exists(wav_path):
            os.unlink(wav_path)

    if not transcript.strip():
        return {"transcript": "", "reply": ""}

    # AI bot disabled — echo transcript back
    return {"transcript": transcript, "reply": transcript}
