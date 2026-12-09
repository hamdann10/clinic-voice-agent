import base64
import json
import xml.etree.ElementTree as ET
from array import array
import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

import app.main as main_module
from app.main import create_app
from app.telephony.plivo import (
    PlivoMediaTransport,
    PlivoStart,
    build_answer_xml,
    parse_start_event,
    resample_24k_to_16k,
)
from app.transport.base import TransportClosed

PUBLIC_HOST = "clinic-voice-agent.up.railway.app"


class FakePlivoSocket:
    """Minimal Starlette WebSocket double for the media adapter."""

    application_state = WebSocketState.CONNECTED

    def __init__(self, query: dict[str, str] | None = None) -> None:
        self.query_params = query or {}
        self.incoming: asyncio.Queue[dict] = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed: tuple[int, str] | None = None
        self.raise_disconnect = False

    async def receive(self) -> dict:
        if self.raise_disconnect:
            raise WebSocketDisconnect(code=1006)
        return await self.incoming.get()

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)
        self.application_state = WebSocketState.DISCONNECTED

    def feed(self, payload: dict) -> None:
        self.incoming.put_nowait(
            {"type": "websocket.receive", "text": json.dumps(payload)}
        )

    def feed_disconnect(self, code: int = 1000) -> None:
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": code})


def _new_socket(query: dict[str, str] | None = None) -> FakePlivoSocket:
    return FakePlivoSocket(query)


def _start() -> PlivoStart:
    return PlivoStart(
        stream_id="stream-1",
        call_id="call-1",
        caller_phone="919876543210",
    )


def test_build_answer_xml_escapes_and_uses_16k_stream():
    xml = build_answer_xml(
        "wss://example.com/ws/plivo?caller=919876543210&call_uuid=abc"
    )

    assert xml.startswith("<Response><Stream ")
    assert xml.endswith("</Stream></Response>")
    assert 'bidirectional="true"' in xml
    assert 'keepCallAlive="true"' in xml
    assert 'contentType="audio/x-l16;rate=16000"' in xml
    assert 'noiseCancellation="true"' in xml
    assert 'noiseCancellationLevel="85"' in xml
    assert "audioTrack" not in xml
    assert "&amp;call_uuid=abc" in xml

    root = ET.fromstring(xml)
    assert root.tag == "Response"
    stream = root.find("Stream")
    assert stream is not None
    assert stream.text == (
        "wss://example.com/ws/plivo?caller=919876543210&call_uuid=abc"
    )


def test_answer_endpoint_posts_valid_xml(settings_memory):
    app = create_app(settings_memory)

    with TestClient(app) as client:
        response = client.post(
            "/telephony/plivo/answer",
            data={
                "From": "+91 98765 43210",
                "To": "08023456789",
                "CallUUID": "abc-123",
            },
            headers={"host": PUBLIC_HOST},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/xml")
    body = response.text
    assert 'bidirectional="true"' in body
    assert 'keepCallAlive="true"' in body
    assert 'contentType="audio/x-l16;rate=16000"' in body
    expected = (
        f"wss://{PUBLIC_HOST}/ws/plivo"
        "?caller=919876543210&amp;call_uuid=abc-123"
    )
    assert expected in body

    root = ET.fromstring(body)
    stream = root.find("Stream")
    assert stream is not None
    assert stream.text == (
        f"wss://{PUBLIC_HOST}/ws/plivo"
        "?caller=919876543210&call_uuid=abc-123"
    )


def test_answer_endpoint_accepts_get_query_params(settings_memory):
    app = create_app(settings_memory)

    with TestClient(app) as client:
        response = client.get(
            "/telephony/plivo/answer",
            params={"From": "09876543210", "CallUUID": "get-1"},
            headers={"host": PUBLIC_HOST},
        )

    assert response.status_code == 200
    assert "caller=919876543210" in response.text
    assert "call_uuid=get-1" in response.text


def test_answer_endpoint_outbound_uses_to_number(settings_memory):
    app = create_app(settings_memory)

    with TestClient(app) as client:
        response = client.post(
            "/telephony/plivo/answer",
            data={
                "Direction": "Outbound",
                "From": "+91 90000 00001",
                "To": "+91 98765 43210",
                "CallUUID": "out-1",
            },
            headers={"host": PUBLIC_HOST},
        )

    assert response.status_code == 200
    assert "caller=919876543210" in response.text
    assert "caller=919000000001" not in response.text
    assert "call_uuid=out-1" in response.text


def test_resample_24k_to_16k_preserves_duration_and_level():
    pcm24 = array("h", [1000] * 2400).tobytes()  # 100 ms at 24 kHz

    pcm16 = resample_24k_to_16k(pcm24)

    assert len(pcm16) == 3200  # 1600 samples = 100 ms at 16 kHz
    samples = array("h")
    samples.frombytes(pcm16)
    assert len(samples) == 1600
    assert all(abs(value - 1000) <= 1 for value in samples)


def test_resample_ignores_incomplete_sample():
    assert resample_24k_to_16k(b"") == b""
    assert resample_24k_to_16k(b"\x01") == b""


def test_parse_start_event_reads_extra_headers_and_query():
    parsed = parse_start_event(
        {
            "event": "start",
            "start": {
                "streamId": "stream-9",
                "callId": "call-9",
                "extra_headers": {"From": "+91 98765-43210"},
            },
        }
    )
    assert parsed.stream_id == "stream-9"
    assert parsed.call_id == "call-9"
    assert parsed.caller_phone == "919876543210"

    fallback = parse_start_event(
        {"event": "start", "start": {"streamId": "s"}},
        {"caller": "919812345678"},
    )
    assert fallback.caller_phone == "919812345678"


async def test_transport_decodes_media_and_closes_on_stop():
    socket = _new_socket()
    transport = PlivoMediaTransport(socket, start=_start())
    await transport.accept()

    pcm = array("h", [321] * 160).tobytes()
    socket.feed(
        {
            "event": "media",
            "media": {
                "track": "inbound",
                "payload": base64.b64encode(pcm).decode("ascii"),
            },
        }
    )
    socket.feed({"event": "stop"})

    chunks: list[bytes] = []
    with pytest.raises(TransportClosed):
        async for chunk in transport.incoming():
            chunks.append(chunk)

    assert chunks == [pcm]

    await transport.close(code=1000, reason="stop")
    assert socket.closed == (1000, "stop")


async def test_transport_sends_16k_play_audio_and_clear():
    socket = _new_socket()
    transport = PlivoMediaTransport(socket, start=_start())

    pcm24 = array("h", [1000] * 2400).tobytes()
    await transport.send_audio(pcm24, turn_id=3)

    assert len(socket.sent) == 1
    frame = socket.sent[0]
    assert frame["event"] == "playAudio"
    assert frame["streamId"] == "stream-1"
    assert frame["media"]["contentType"] == "audio/x-l16"
    assert frame["media"]["sampleRate"] == 16000
    out_pcm = base64.b64decode(frame["media"]["payload"])
    assert len(out_pcm) == 3200

    await transport.clear_playback(turn_id=3)
    assert socket.sent[-1] == {
        "event": "clearAudio",
        "streamId": "stream-1",
    }


async def test_transport_treats_websocket_disconnect_as_end_of_call():
    socket = _new_socket()
    transport = PlivoMediaTransport(socket, start=_start())
    socket.raise_disconnect = True

    with pytest.raises(TransportClosed):
        async for _chunk in transport.incoming():
            pass


async def test_transport_treats_disconnect_frame_as_end_of_call():
    socket = _new_socket()
    transport = PlivoMediaTransport(socket, start=_start())
    socket.feed_disconnect(code=1001)

    with pytest.raises(TransportClosed):
        async for _chunk in transport.incoming():
            pass


class _RecordingSession:
    """Capture what the /ws/plivo route hands to VoiceSession."""

    instances: list["_RecordingSession"] = []

    def __init__(self, transport, **kwargs) -> None:
        self.transport = transport
        self.caller_phone: str | None = None
        self.received = bytearray()
        _RecordingSession.instances.append(self)

    async def run(self) -> None:
        await self.transport.accept()
        self.caller_phone = self.transport.caller_phone
        async for item in self.transport.incoming():
            if isinstance(item, (bytes, bytearray)):
                self.received.extend(item)
                return


def test_plivo_websocket_accepts_without_origin(settings_memory, monkeypatch):
    _RecordingSession.instances = []
    monkeypatch.setattr(main_module, "VoiceSession", _RecordingSession)
    app = create_app(settings_memory)

    pcm = array("h", [456] * 160).tobytes()
    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/plivo", headers={"host": PUBLIC_HOST}
        ) as websocket:
            websocket.send_json(
                {
                    "event": "start",
                    "start": {
                        "streamId": "stream-1",
                        "callId": "call-1",
                        "extra_headers": {"From": "+91 98765 43210"},
                    },
                }
            )
            websocket.send_json(
                {
                    "event": "media",
                    "media": {
                        "track": "inbound",
                        "payload": base64.b64encode(pcm).decode("ascii"),
                    },
                }
            )

    record = _RecordingSession.instances[-1]
    assert record.caller_phone == "919876543210"
    assert bytes(record.received) == pcm
