import asyncio
import base64
import json
import logging

import pytest
from pydantic import ValidationError
from websockets.exceptions import ConnectionClosedError, InvalidStatus
from websockets.http11 import Response
from websockets.protocol import State

from app.config import ClinicConfig
from app.settings import Settings
from app.speech.audio_format import BROWSER_OUTPUT
from app.speech import tts_elevenlabs
from app.speech.tts_elevenlabs import (
    ElevenLabsTTSClient,
    parse_elevenlabs_message,
    uses_dialogue_protocol,
)
from app.speech.tts_sarvam import SarvamTTSClient, TTSError


class FakeSocket:
    """Minimal stand-in for a websockets ClientConnection."""

    def __init__(self, frames: list[str] | None = None) -> None:
        self.frames = list(frames or [])
        self.sent: list[dict] = []
        self.closed = False
        self.state = State.OPEN

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        while not self.frames:
            # Keep the pending recv cancellable instead of failing fast.
            await asyncio.sleep(3600)
        item = self.frames.pop(0)
        if isinstance(item, BaseException):
            # A real socket can only close after the flush frame is on the
            # wire; give the pending send task a chance to finish first.
            for _ in range(5):
                await asyncio.sleep(0)
            raise item
        return item

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED


def _audio_frame(pcm: bytes) -> str:
    return json.dumps({"audio": base64.b64encode(pcm).decode()})


def _patch_connect(monkeypatch, socket: FakeSocket) -> list[tuple]:
    calls: list[tuple] = []

    async def fake_connect(url: str, **kwargs):
        calls.append((url, kwargs))
        return socket

    monkeypatch.setattr(tts_elevenlabs, "connect", fake_connect)
    return calls


@pytest.fixture
def no_warm(monkeypatch):
    """Disable the spare-socket warm-up so tests open exactly one socket."""
    monkeypatch.setattr(
        ElevenLabsTTSClient, "_schedule_warm", lambda self: None
    )


def _client(
    cfg: ClinicConfig, model_id: str = "eleven_v4_turbo"
) -> ElevenLabsTTSClient:
    return ElevenLabsTTSClient(
        "test-key",
        cfg,
        BROWSER_OUTPUT,
        voice_id="voice_123",
        model_id=model_id,
    )


def test_parse_message_kinds():
    pcm = b"\x01\x02"
    assert parse_elevenlabs_message(_audio_frame(pcm)) == ("audio", pcm)
    assert parse_elevenlabs_message(json.dumps({"isFinal": True})) == (
        "final",
        None,
    )
    assert parse_elevenlabs_message(json.dumps({"is_final": True})) == (
        "final",
        None,
    )
    assert parse_elevenlabs_message(
        json.dumps({"is_final_audio_for_turn": True})
    ) == ("final", None)
    assert parse_elevenlabs_message(json.dumps({"error": "boom"})) == (
        "error",
        "boom",
    )
    assert parse_elevenlabs_message(json.dumps({"isFinal": False})) == (
        "other",
        None,
    )
    assert parse_elevenlabs_message("not-json") == ("other", None)


def test_dialogue_protocol_is_model_driven():
    assert uses_dialogue_protocol("eleven_v4_turbo")
    assert uses_dialogue_protocol("eleven_v4")
    assert uses_dialogue_protocol("eleven_v3_conversational")
    assert not uses_dialogue_protocol("eleven_flash_v2_5")
    assert not uses_dialogue_protocol("eleven_multilingual_v2")


async def test_dialogue_stream_uses_voices_inputs_and_close_socket(
    cfg, monkeypatch, no_warm
):
    socket = FakeSocket(
        [
            _audio_frame(b"\x01\x02"),
            json.dumps({"is_final_audio_for_turn": False}),
            _audio_frame(b"\x03"),
            json.dumps({"is_final_audio_for_turn": True}),
            _audio_frame(b"\xff"),
        ]
    )
    calls = _patch_connect(monkeypatch, socket)
    client = _client(cfg, "eleven_v4_turbo")

    async def texts():
        yield "ശരി, ഒന്ന് നോക്കട്ടെ..."
        yield ""

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    # Stops at is_final_audio_for_turn; the trailing frame is never read.
    assert chunks == [b"\x01\x02", b"\x03"]

    url, kwargs = calls[0]
    assert url.startswith(
        "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input?"
    )
    assert "model_id=eleven_v4_turbo" in url
    assert "output_format=pcm_24000" in url
    assert "language_code=ml" in url
    assert "/voice_123/" not in url
    assert kwargs["additional_headers"]["xi-api-key"] == "test-key"

    assert socket.sent[0] == {
        "voices": ["voice_123"],
        "voice_settings": {
            "stability": 0.65,
            "similarity_boost": 0.80,
            "style": 0.0,
        },
    }
    assert socket.sent[1] == {
        "inputs": [
            {"text": "ശരി, ഒന്ന് നോക്കട്ടെ... ", "voice_id": "voice_123"}
        ]
    }
    assert socket.sent[-1] == {"close_socket": True}
    assert all("text" not in frame for frame in socket.sent)
    assert socket.closed

    await client.aclose()


async def test_dialogue_close_without_final_frame_ends_turn(
    cfg, monkeypatch, no_warm
):
    socket = FakeSocket(
        [
            _audio_frame(b"\x05"),
            ConnectionClosedError(None, None),
        ]
    )
    _patch_connect(monkeypatch, socket)
    client = _client(cfg)

    async def texts():
        yield "ഒരു നിമിഷം..."

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    assert chunks == [b"\x05"]
    assert {"close_socket": True} in socket.sent
    await client.aclose()


async def test_legacy_model_keeps_tts_stream_input(cfg, monkeypatch, no_warm):
    socket = FakeSocket(
        [_audio_frame(b"\x0a"), json.dumps({"isFinal": True})]
    )
    calls = _patch_connect(monkeypatch, socket)
    client = _client(cfg, "eleven_flash_v2_5")

    async def texts():
        yield "ശരി"

    chunks = [chunk async for chunk in client.synthesize_stream(texts())]

    assert chunks == [b"\x0a"]
    url, _ = calls[0]
    assert "/v1/text-to-speech/voice_123/stream-input" in url
    assert "model_id=eleven_flash_v2_5" in url
    assert "language_code" not in url
    assert socket.sent[0]["text"] == " "
    assert socket.sent[1]["text"] == "ശരി "
    assert socket.sent[-1]["text"] == ""
    await client.aclose()


async def test_handshake_failure_logs_status_and_body(
    cfg, monkeypatch, no_warm, caplog
):
    response = Response(
        401,
        "Unauthorized",
        None,
        b'{"detail":{"status":"invalid_api_key"}}',
    )

    async def fake_connect(url: str, **kwargs):
        raise InvalidStatus(response)

    monkeypatch.setattr(tts_elevenlabs, "connect", fake_connect)
    client = _client(cfg)

    async def texts():
        yield "ശരി"

    with caplog.at_level(
        logging.ERROR, logger="app.speech.tts_elevenlabs"
    ):
        with pytest.raises(TTSError) as excinfo:
            _ = [chunk async for chunk in client.synthesize_stream(texts())]

    message = str(excinfo.value)
    assert "http_401 Unauthorized" in message
    assert "model=eleven_v4_turbo" in message
    assert "invalid_api_key" in message
    assert message.isascii()
    assert "elevenlabs_ws_handshake_failed" in caplog.text
    assert "http_401" in caplog.text
    await client.aclose()


async def test_error_frame_raises_ttserror(cfg, monkeypatch, no_warm):
    socket = FakeSocket([json.dumps({"error": "voice not found"})])
    _patch_connect(monkeypatch, socket)
    client = _client(cfg)

    async def texts():
        yield "ശരി"

    with pytest.raises(TTSError, match="voice not found"):
        _ = [chunk async for chunk in client.synthesize_stream(texts())]

    assert socket.closed
    await client.aclose()


async def test_cancel_mid_stream_closes_socket(cfg, monkeypatch, no_warm):
    socket = FakeSocket(
        [_audio_frame(b"\x07"), _audio_frame(b"\x08"), _audio_frame(b"\x09")]
    )
    _patch_connect(monkeypatch, socket)
    client = _client(cfg)

    async def texts():
        yield "നാളെ രാവിലെ ഒരു slot ഉണ്ട്."
        await asyncio.sleep(3600)

    stream = client.synthesize_stream(texts())
    first = await anext(stream)
    assert first == b"\x07"
    assert not socket.closed

    await stream.aclose()

    assert socket.closed
    await client.aclose()


def test_rejects_non_24k_format(cfg):
    from app.speech.audio_format import AudioFormat

    fmt = AudioFormat(encoding="linear16", sample_rate=16000)
    with pytest.raises(ValueError, match="24000"):
        ElevenLabsTTSClient(
            "key", cfg, fmt, voice_id="voice_123"
        )


def test_tts_provider_switches_client(cfg):
    from app.main import _build_tts

    eleven_settings = Settings(
        tts_provider="elevenlabs",
        elevenlabs_api_key="el-key",
        elevenlabs_voice_id="voice_123",
        elevenlabs_model_id="eleven_v4_turbo",
        sarvam_api_key="sarvam-key",
        groq_api_key="groq-key",
    )
    client = _build_tts(eleven_settings, cfg, BROWSER_OUTPUT)
    assert isinstance(client, ElevenLabsTTSClient)

    sarvam_settings = Settings(
        tts_provider="sarvam",
        sarvam_api_key="sarvam-key",
        groq_api_key="groq-key",
    )
    fallback = _build_tts(sarvam_settings, cfg, BROWSER_OUTPUT)
    assert isinstance(fallback, SarvamTTSClient)


def test_elevenlabs_requires_key_and_voice():
    with pytest.raises(ValidationError):
        Settings(
            tts_provider="elevenlabs",
            elevenlabs_api_key="",
            elevenlabs_voice_id="voice_123",
            sarvam_api_key="sarvam-key",
            groq_api_key="groq-key",
        )
    with pytest.raises(ValidationError):
        Settings(
            tts_provider="elevenlabs",
            elevenlabs_api_key="el-key",
            elevenlabs_voice_id="",
            sarvam_api_key="sarvam-key",
            groq_api_key="groq-key",
        )
