"""
Twilio webhook routes.

Flow:
  POST /twilio/voice  ← Twilio calls this when the phone rings.
      → Returns TwiML that opens a <Stream> WebSocket back to /stream/ws
  POST /twilio/status ← optional call-status callback
"""

import logging

from fastapi import APIRouter, Form, Request, Response
from twilio.request_validator import RequestValidator

from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


def _validate_twilio_signature(request: Request, body: bytes) -> bool:
    """Reject requests that don't carry a valid Twilio signature."""
    validator = RequestValidator(settings.twilio_auth_token)
    signature = request.headers.get("X-Twilio-Signature", "")
    url = str(request.url)
    return validator.validate(url, body.decode(), signature)


@router.post("/voice")
async def incoming_call(request: Request):
    """
    Twilio hits this endpoint when a call comes in.
    We return TwiML that:
      1. Says a short greeting.
      2. Opens a bi-directional media stream over WebSocket so we can
         receive the caller's audio and stream TTS audio back in real time.
    """
    body = await request.body()
    if settings.twilio_auth_token and not _validate_twilio_signature(request, body):
        logger.warning("Invalid Twilio signature – rejecting request")
        return Response(content="Forbidden", status_code=403)

    ws_url = str(request.base_url).rstrip("/").replace("http", "ws") + "/stream/ws"

    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="alice">Please hold while we connect you to our assistant.</Say>
  <Connect>
    <Stream url="{ws_url}" />
  </Connect>
</Response>"""

    logger.info("Incoming call – returning TwiML with stream URL: %s", ws_url)
    return Response(content=twiml, media_type="application/xml")


@router.post("/status")
async def call_status(
    CallSid: str = Form(default=""),
    CallStatus: str = Form(default=""),
):
    """Receives call-status events (optional, for logging/analytics)."""
    logger.info("Call %s status: %s", CallSid, CallStatus)
    return {"sid": CallSid, "status": CallStatus}
