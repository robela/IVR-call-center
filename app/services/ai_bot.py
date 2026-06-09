"""
Hepassit AI bot service.

Sends the caller's transcript to the Hepassit AI API and returns
the text reply to be spoken back to the caller.

The conversation history is kept per call session so the bot maintains
context throughout the call. In a production system you would key the
history by call SID; here we use a simple module-level dict.
"""

import logging
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Simple in-process conversation store keyed by session_id.
# Replace with Redis or a database for multi-process deployments.
_conversation_store: dict[str, list[dict[str, str]]] = {}


def get_history(session_id: str) -> list[dict[str, str]]:
    return _conversation_store.setdefault(session_id, [])


def clear_history(session_id: str) -> None:
    _conversation_store.pop(session_id, None)


async def get_ai_response(
    transcript: str,
    session_id: str = "default",
) -> str:
    """
    Send *transcript* to the Hepassit AI API and return the assistant reply.

    Args:
        transcript: The caller's spoken text (from STT).
        session_id: Identifier for this call session (e.g. Twilio CallSid).

    Returns:
        The assistant's text reply.
    """
    history = get_history(session_id)
    history.append({"role": "user", "content": transcript})

    payload: dict[str, Any] = {
        "model": settings.hepassit_model,
        "messages": [
            {"role": "system", "content": settings.hepassit_system_prompt},
            *history,
        ],
    }

    headers = {
        "Authorization": f"Bearer {settings.hepassit_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(
            settings.hepassit_api_url,
            headers=headers,
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    # Support both OpenAI-compatible and a simple {"reply": "…"} response shape.
    reply: str = ""
    if "choices" in data:
        reply = data["choices"][0]["message"]["content"]
    elif "reply" in data:
        reply = data["reply"]
    elif "response" in data:
        reply = data["response"]
    else:
        logger.warning("Unexpected Hepassit response shape: %s", list(data.keys()))
        reply = str(data)

    history.append({"role": "assistant", "content": reply})
    logger.debug("AI reply for session %s: %s", session_id, reply)
    return reply
