"""
Speech-to-Text service.

Supports multiple backends selected by settings.stt_provider:
  - deepgram   : Deepgram Nova-2 REST API
  - assemblyai : AssemblyAI REST API
  - google     : Google Cloud Speech-to-Text
  - whisper    : faster-whisper (local, CPU/GPU)
"""

import io
import logging
import wave

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache — loaded once, reused on every call
# ---------------------------------------------------------------------------
_whisper_model_obj = None
_whisper_processor_obj = None


def _get_whisper_model_direct():
    global _whisper_model_obj
    if _whisper_model_obj is None:
        import torch
        import whisper as oai_whisper
        logger.info("Loading openai-whisper '%s'…", settings.whisper_model)
        _whisper_model_obj = oai_whisper.load_model(
            settings.whisper_model,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        logger.info("openai-whisper '%s' ready.", settings.whisper_model)
    return _whisper_model_obj


def _run_whisper_pipeline(file_path: str) -> str:
    """Transcribe a 16 kHz mono WAV file with forced Amharic output."""
    import torch
    model = _get_whisper_model_direct()

    result = model.transcribe(
        file_path,
        language="am",
        task="transcribe",
        fp16=torch.cuda.is_available(),
        temperature=0.0,
        no_speech_threshold=0.6,
        compression_ratio_threshold=2.4,
        condition_on_previous_text=False,
    )
    text = result["text"].strip()

    # Guard against hallucinated repetitive output
    stripped = text.replace(" ", "")
    if stripped and len(set(stripped)) < 4:
        logger.warning("Hallucination detected, discarding: %r", text[:60])
        return ""

    logger.info("Whisper result: %r", text)
    return text



def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int = 8000, channels: int = 1) -> bytes:
    """Wrap raw PCM bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


async def transcribe_audio(pcm_audio: bytes) -> str:
    """Dispatch to the configured STT provider and return the transcript."""
    provider = settings.stt_provider.lower()
    if provider == "deepgram":
        return await _deepgram(pcm_audio)
    elif provider == "assemblyai":
        return await _assemblyai(pcm_audio)
    elif provider == "google":
        return await _google(pcm_audio)
    elif provider == "whisper":
        import asyncio, tempfile, os
        wav_bytes = _pcm_to_wav_bytes(pcm_audio)
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        try:
            os.write(fd, wav_bytes)
            os.close(fd)
            return await asyncio.to_thread(_run_whisper_pipeline, tmp)
        finally:
            os.unlink(tmp)
    else:
        raise ValueError(f"Unknown STT provider: {provider!r}")


async def transcribe_file(file_path: str) -> str:
    """
    Transcribe directly from a file path (WebM, OGG, WAV, MP3, etc.).
    Uses faster-whisper with libav — no manual PCM conversion needed.
    """
    import asyncio

    provider = settings.stt_provider.lower()
    if provider == "deepgram":
        return await _deepgram_file(file_path)
    elif provider == "huggingface-amharic":
        return await _huggingface_amharic_file(file_path)
    elif provider == "omniasr":
        return await _omniasr_file(file_path)
    elif provider == "ethio-asr":
        return await _ethioasr_file(file_path)

    return await asyncio.to_thread(_run_whisper_pipeline, file_path)
# ---------------------------------------------------------------------------
# EthioASR — badrex/Ethio-ASR-multilingual-94M (AfriHuBERT CTC, 5 Ethiopian langs)
# ---------------------------------------------------------------------------

_ethioasr_model = None
_ethioasr_processor = None


def _get_ethioasr_model():
    global _ethioasr_model, _ethioasr_processor
    if _ethioasr_model is None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        model_id = settings.ethio_asr_model
        logger.info("Loading EthioASR model '%s'…", model_id)
        _ethioasr_processor = AutoProcessor.from_pretrained(model_id)
        _ethioasr_model = AutoModelForCTC.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ethioasr_model = _ethioasr_model.to(device).eval()
        logger.info("EthioASR ready on %s.", device)
    return _ethioasr_model, _ethioasr_processor


def _run_ethioasr(file_path: str) -> str:
    import re
    import torch
    import soundfile as sf

    model, processor = _get_ethioasr_model()
    device = next(model.parameters()).device

    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    pred_ids = torch.argmax(logits, dim=-1)
    text = processor.batch_decode(pred_ids)[0].strip()
    # Strip language tag prefix like [AMH], [TIG], etc.
    text = re.sub(r'^\[\w+\]\s*', '', text).strip()

    # Reject output if fewer than 40% of letters are Ethiopic script
    letters = [c for c in text if c.isalpha()]
    if letters:
        ethiopic = sum(1 for c in letters if '\u1200' <= c <= '\u137f' or '\u1380' <= c <= '\u139f')
        if ethiopic / len(letters) < 0.4:
            logger.warning("EthioASR non-Ethiopic output discarded: %r", text[:60])
            return ""

    logger.info("EthioASR result: %r", text)
    return text


async def _ethioasr_file(file_path: str) -> str:
    import asyncio
    return await asyncio.to_thread(_run_ethioasr, file_path)


# ---------------------------------------------------------------------------
# omniASR — Wav2Vec2ForCTC (ilhanemirhan/omniASR_CTC_7B or _1B)
# ---------------------------------------------------------------------------

_omniasr_model = None
_omniasr_processor = None


def _get_omniasr_model():
    global _omniasr_model, _omniasr_processor
    if _omniasr_model is None:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        model_id = settings.omni_asr_model
        logger.info("Loading omniASR model '%s'…", model_id)
        _omniasr_processor = Wav2Vec2Processor.from_pretrained(model_id)
        _omniasr_model = Wav2Vec2ForCTC.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _omniasr_model = _omniasr_model.to(device)
        _omniasr_model.eval()
        logger.info("omniASR ready on %s.", device)
    return _omniasr_model, _omniasr_processor


def _run_omniasr(file_path: str) -> str:
    import torch
    import soundfile as sf

    model, processor = _get_omniasr_model()
    device = next(model.parameters()).device

    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    text = processor.batch_decode(predicted_ids)[0].strip()
    logger.info("omniASR result: %r", text)
    return text


async def _omniasr_file(file_path: str) -> str:
    import asyncio
    return await asyncio.to_thread(_run_omniasr, file_path)


# ---------------------------------------------------------------------------
# Hugging Face CTranslate2 Amharic Whisper
# ---------------------------------------------------------------------------

_hf_amharic_model = None

async def _huggingface_amharic_file(file_path: str) -> str:
    """Transcribe Amharic audio using daswer123/whisper-small-amharic-ct2 via faster-whisper."""
    global _hf_amharic_model
    import asyncio
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    if _hf_amharic_model is None:
        logger.info("Downloading/loading daswer123/whisper-small-amharic-ct2…")
        model_path = snapshot_download("daswer123/whisper-small-amharic-ct2")
        logger.info("Model path: %s", model_path)
        _hf_amharic_model = WhisperModel(model_path, device="auto", compute_type="int8")
        logger.info("Amharic Whisper model loaded.")

    def _do() -> str:
        segments, info = _hf_amharic_model.transcribe(
            file_path,
            language="am",
            task="transcribe",
            initial_prompt="አማርኛ ንግግር፡",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            temperature=[0.0, 0.2, 0.4],
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            repetition_penalty=1.3,
        )
        text = " ".join(seg.text.strip() for seg in segments)

        # Guard against hallucinated repetitive output
        if text and len(set(text.replace(" ", ""))) < 4:
            logger.warning("Hallucination detected, discarding: %r", text[:60])
            return ""

        logger.info(
            "HuggingFace Amharic transcription — lang='%s' (prob=%.2f), result=%r",
            info.language, info.language_probability, text,
        )
        return text.strip()

    return await asyncio.to_thread(_do)


# ---------------------------------------------------------------------------
# Deepgram
# ---------------------------------------------------------------------------

async def _deepgram(pcm_audio: bytes) -> str:
    wav_bytes = _pcm_to_wav_bytes(pcm_audio)
    headers = {
        "Authorization": f"Token {settings.deepgram_api_key}",
        "Content-Type": "audio/wav",
    }
    params = {
        "model": "nova-2",
        "language": settings.whisper_language,  # reuse same language code, e.g. "am"
        "punctuate": "true",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.deepgram.com/v1/listen",
            headers=headers,
            params=params,
            content=wav_bytes,
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        return data["results"]["channels"][0]["alternatives"][0]["transcript"]
    except (KeyError, IndexError):
        logger.warning("Deepgram returned unexpected structure: %s", data)
        return ""


async def _deepgram_file(file_path: str) -> str:
    """Send a raw file (WebM/OGG/WAV) directly to Deepgram — better quality than PCM roundtrip."""
    with open(file_path, "rb") as f:
        audio_bytes = f.read()
    headers = {
        "Authorization": f"Token {settings.deepgram_api_key}",
        "Content-Type": "audio/webm",
    }
    params = {
        "model": "whisper",
        "language": settings.whisper_language,
        "punctuate": "true",
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.deepgram.com/v1/listen",
            headers=headers,
            params=params,
            content=audio_bytes,
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        return data["results"]["channels"][0]["alternatives"][0]["transcript"]
    except (KeyError, IndexError):
        logger.warning("Deepgram returned unexpected structure: %s", data)
        return ""


# ---------------------------------------------------------------------------
# AssemblyAI
# ---------------------------------------------------------------------------

async def _assemblyai(pcm_audio: bytes) -> str:
    wav_bytes = _pcm_to_wav_bytes(pcm_audio)
    headers = {"authorization": settings.assemblyai_api_key}

    async with httpx.AsyncClient(timeout=30) as client:
        # Upload audio
        upload_resp = await client.post(
            "https://api.assemblyai.com/v2/upload",
            headers=headers,
            content=wav_bytes,
        )
        upload_resp.raise_for_status()
        audio_url = upload_resp.json()["upload_url"]

        # Request transcription
        tx_resp = await client.post(
            "https://api.assemblyai.com/v2/transcript",
            headers=headers,
            json={"audio_url": audio_url},
        )
        tx_resp.raise_for_status()
        tx_id = tx_resp.json()["id"]

        # Poll until complete
        import asyncio
        while True:
            poll = await client.get(
                f"https://api.assemblyai.com/v2/transcript/{tx_id}",
                headers=headers,
            )
            poll.raise_for_status()
            status = poll.json()["status"]
            if status == "completed":
                return poll.json().get("text", "")
            elif status == "error":
                logger.error("AssemblyAI error: %s", poll.json())
                return ""
            await asyncio.sleep(1)


# ---------------------------------------------------------------------------
# Google Cloud Speech-to-Text
# ---------------------------------------------------------------------------

async def _google(pcm_audio: bytes) -> str:
    import asyncio
    from google.cloud import speech  # type: ignore

    client = speech.SpeechAsyncClient()
    audio = speech.RecognitionAudio(content=pcm_audio)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=settings.audio_sample_rate,
        language_code="en-US",
    )
    response = await client.recognize(config=config, audio=audio)
    for result in response.results:
        return result.alternatives[0].transcript
    return ""


# ---------------------------------------------------------------------------
# faster-whisper (local) — kept for PCM path fallback
# ---------------------------------------------------------------------------

async def _whisper_local(pcm_audio: bytes) -> str:
    import asyncio
    import tempfile, os

    wav_bytes = _pcm_to_wav_bytes(pcm_audio)
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    try:
        os.write(fd, wav_bytes)
        os.close(fd)
        return await asyncio.to_thread(_run_whisper_pipeline, tmp)
    finally:
        os.unlink(tmp)
