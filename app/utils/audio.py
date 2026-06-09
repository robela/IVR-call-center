"""
Audio utility helpers.

mulaw ↔ PCM conversion and Twilio Media Stream message builder.
"""

import base64
import struct
import sys

# audioop is part of the stdlib in Python <=3.12; audioop-lts provides it for 3.13+
if sys.version_info >= (3, 13):
    import audioop  # type: ignore  # audioop-lts
else:
    import audioop  # noqa: F401 – stdlib


def mulaw_to_pcm(mulaw_bytes: bytes) -> bytes:
    """Convert 8-bit mulaw (8 kHz) to 16-bit linear PCM (8 kHz)."""
    return audioop.ulaw2lin(mulaw_bytes, 2)


def pcm_to_mulaw(pcm_bytes: bytes) -> bytes:
    """Convert 16-bit linear PCM (8 kHz) to 8-bit mulaw (8 kHz)."""
    return audioop.lin2ulaw(pcm_bytes, 2)


def build_twilio_media_message(stream_sid: str, mulaw_chunk: bytes) -> dict:
    """
    Build a Twilio Media Stream JSON message that sends audio to the caller.

    https://www.twilio.com/docs/voice/twiml/stream#message-media-to-twilio
    """
    return {
        "event": "media",
        "streamSid": stream_sid,
        "media": {
            "payload": base64.b64encode(mulaw_chunk).decode("utf-8"),
        },
    }
