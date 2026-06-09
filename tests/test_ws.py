"""
Manual WebSocket test – simulates what Twilio Media Streams sends.
Run with:  python tests/test_ws.py
"""

import asyncio
import base64
import json
import wave
import audioop

import websockets

WS_URL = "ws://localhost:8000/stream/ws"

# Generate 2 seconds of silence as mulaw to open the stream,
# then a short tone so STT has something to transcribe.
def _silence_mulaw(duration_ms: int, sample_rate: int = 8000) -> bytes:
    num_samples = int(sample_rate * duration_ms / 1000)
    pcm = b"\x00\x00" * num_samples          # 16-bit silence
    return audioop.lin2ulaw(pcm, 2)


def _load_wav_as_mulaw(path: str) -> bytes:
    """Load a WAV file and convert to 8 kHz mulaw."""
    with wave.open(path, "rb") as wf:
        pcm = wf.readframes(wf.getnframes())
        src_rate = wf.getframerate()
    if src_rate != 8000:
        pcm, _ = audioop.ratecv(pcm, 2, 1, src_rate, 8000, None)
    return audioop.lin2ulaw(pcm, 2)


async def run(audio_path: str | None = None):
    print(f"Connecting to {WS_URL} …")
    async with websockets.connect(
        WS_URL,
        additional_headers={"Origin": "http://localhost:8000"},
    ) as ws:
        stream_sid = "test-stream-001"

        # 1. Send start event
        await ws.send(json.dumps({
            "event": "start",
            "start": {"streamSid": stream_sid},
        }))
        print("Sent: start")

        # 2. Send audio frames
        if audio_path:
            mulaw = _load_wav_as_mulaw(audio_path)
            print(f"Sending WAV file ({len(mulaw)} mulaw bytes) …")
        else:
            # Send 1 s of fake audio followed by 600 ms silence to trigger VAD
            mulaw = _silence_mulaw(200) + b"\x7f" * 1600 + _silence_mulaw(600)
            print("Sending synthetic audio …")

        chunk_size = 160  # 20 ms
        for i in range(0, len(mulaw), chunk_size):
            chunk = mulaw[i : i + chunk_size]
            await ws.send(json.dumps({
                "event": "media",
                "media": {"payload": base64.b64encode(chunk).decode()},
            }))
        await asyncio.sleep(0.05)

        # 3. Send stop and collect any response frames
        await ws.send(json.dumps({"event": "stop"}))
        print("Sent: stop – waiting for TTS response frames …")

        received = 0
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    data = json.loads(msg)
                    if data.get("event") == "media":
                        received += len(base64.b64decode(data["media"]["payload"]))
                        print(f"  Received TTS audio: {received} mulaw bytes so far …")
                except asyncio.TimeoutError:
                    print("  (no more frames after 5 s – pipeline complete or STT returned empty)")
                    break
        except websockets.exceptions.ConnectionClosed:
            pass

        print(f"Done. Total TTS audio received: {received} bytes")
        if received == 0:
            print("\nTip: pass a real WAV file to get a full STT→AI→TTS response:")
            print("  python tests/test_ws.py /path/to/speech.wav")


if __name__ == "__main__":
    import sys
    wav = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(run(wav))
