import asyncio

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.main as main_module
from app.main import create_app

PUBLIC_HOST = "clinic-voice-agent.up.railway.app"


class _AcceptOnlySession:
    """Stands in for VoiceSession: accept the socket, then wait for close.

    The /ws tests only exercise the Origin gate, so they must not open Sarvam
    or Groq connections. Accepting through the real transport still proves the
    handshake reached Starlette.
    """

    def __init__(self, transport, **kwargs) -> None:
        self._transport = transport

    async def run(self) -> None:
        await self._transport.accept()
        await asyncio.sleep(3600)


def _connect(client: TestClient, *, host: str, origin: str):
    return client.websocket_connect(
        "/ws",
        headers={
            "host": host,
            "origin": origin,
            "x-forwarded-proto": "https",
        },
    )


def test_ws_accepts_same_origin_behind_railway_proxy(
    settings_memory, monkeypatch
):
    monkeypatch.setattr(main_module, "VoiceSession", _AcceptOnlySession)
    app = create_app(settings_memory)

    with TestClient(app) as client:
        with _connect(
            client, host=PUBLIC_HOST, origin=f"https://{PUBLIC_HOST}"
        ):
            pass


def test_ws_accepts_loopback_dev_origin(settings_memory, monkeypatch):
    monkeypatch.setattr(main_module, "VoiceSession", _AcceptOnlySession)
    app = create_app(settings_memory)

    with TestClient(app) as client:
        with _connect(
            client,
            host="localhost:8000",
            origin="http://localhost:8000",
        ):
            pass


def test_ws_accepts_configured_allowed_origin(settings_memory, monkeypatch):
    monkeypatch.setattr(main_module, "VoiceSession", _AcceptOnlySession)
    settings = settings_memory.model_copy(
        update={"allowed_origins": "https://ui.example.com"}
    )
    app = create_app(settings)

    with TestClient(app) as client:
        with _connect(
            client,
            host=PUBLIC_HOST,
            origin="https://ui.example.com",
        ):
            pass


def test_ws_rejects_foreign_origin(settings_memory, caplog):
    app = create_app(settings_memory)

    with TestClient(app) as client:
        with caplog.at_level("WARNING", logger="app.main"):
            with pytest.raises(WebSocketDisconnect) as excinfo:
                with _connect(
                    client,
                    host=PUBLIC_HOST,
                    origin="https://evil.example.com",
                ):
                    pass

    assert excinfo.value.code == 1008
    assert "ws_origin_rejected" in caplog.text
