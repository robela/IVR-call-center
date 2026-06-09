"""
Basic smoke tests.
"""

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_twilio_voice_returns_twiml(monkeypatch):
    # Disable signature validation for tests
    monkeypatch.setattr("app.config.settings.twilio_auth_token", "")
    response = client.post("/twilio/voice")
    assert response.status_code == 200
    assert "application/xml" in response.headers["content-type"]
    assert "<Stream" in response.text
