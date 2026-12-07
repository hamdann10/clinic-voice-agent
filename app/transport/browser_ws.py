"""BrowserWebSocketTransport: :class:`AudioTransport` over a Starlette WebSocket.

Implements the browser <-> FastAPI wire protocol from SPEC §2.7:

* ``accept()``: enforces the Origin allowlist and consumes the first message,
  which must be a ``ClientStart`` within 5 s (else close ``1008``).
* ``incoming()``: yields caller audio bytes (binary frames, <= 6400 bytes) and
  parsed client control events. Malformed JSON -> ``bad_message`` (fatal=False)
  and we keep consuming.
* Sends are serialized with an ``asyncio.Lock`` (Starlette websockets are not
  concurrency-safe for sends).
* All ``send_*`` methods on a closed transport are best effort no-ops.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from typing import AsyncIterator

from starlette.websockets import WebSocket, WebSocketState

from app.speech.audio_format import BROWSER_INPUT, BROWSER_OUTPUT
from app.transport.base import AudioTransport, TransportClosed
from app.transport.protocol import (
    CLIENT_EVENT_ADAPTER,
    ClientEvent,
    ClientStart,
    ServerClear,
    ServerError,
    ServerEvent,
)

logger = logging.getLogger(__name__)

START_TIMEOUT_S = 5.0
CLOSE_ORIGIN_CODE = 1008
CLOSE_NO_START_CODE = 1008
CLOSE_FRAME_TOO_LARGE_CODE = 1009


class _BadMessage:
    """Internal sentinel: the frame was unparseable; report and keep going."""


class BrowserWebSocketTransport(AudioTransport):
    input_format = BROWSER_INPUT
    output_format = BROWSER_OUTPUT
    MAX_FRAME_BYTES = 6400

    def __init__(self, websocket: WebSocket, allowed_origins: set[str]) -> None:
        self._websocket = websocket
        self._allowed_origins = set(allowed_origins)
        self._send_lock = asyncio.Lock()
        # Set from ClientStart in accept(); read by the pipeline as caller ID.
        self.caller_phone: str | None = None

    # ---- low-level sends --------------------------------------------------
    async def _send_json(self, event: ServerEvent) -> None:
        async with self._send_lock:
            payload = (
                event.model_dump(mode="json")
                if hasattr(event, "model_dump")
                else event
            )
            await self._websocket.send_json(payload)

    async def _send_bytes(self, turn_id: int, pcm: bytes) -> None:
        async with self._send_lock:
            await self._websocket.send_bytes(struct.pack("<I", turn_id) + pcm)

    async def _close(self, code: int, reason: str) -> None:
        try:
            await self._websocket.close(code=code, reason=reason or "")
        except Exception:  # noqa: BLE001 - closing a dead socket is best effort
            pass

    # ---- inbound ---------------------------------------------------------
    async def _next_message(self) -> ClientEvent | bytes | _BadMessage:
        message = await self._websocket.receive()
        if message["type"] == "websocket.disconnect":
            raise TransportClosed("disconnected")
        if message["type"] != "websocket.receive":
            raise TransportClosed("protocol_error")

        if "text" in message and message["text"] is not None:
            try:
                payload = json.loads(message["text"])
                event = CLIENT_EVENT_ADAPTER.validate_python(payload)
            except Exception:  # noqa: BLE001 - bad JSON or bad schema -> bad_message
                logger.warning("ws_bad_message origin=%s", self._websocket.headers.get("origin"))
                await self._send_json(
                    ServerError(
                        code="bad_message",
                        message="malformed client frame",
                        fatal=False,
                    )
                )
                return _BadMessage()
            return event

        if "bytes" in message and message["bytes"] is not None:
            frame = bytes(message["bytes"])
            if len(frame) > self.MAX_FRAME_BYTES:
                await self._close(CLOSE_FRAME_TOO_LARGE_CODE, "frame_too_large")
                raise TransportClosed("frame_too_large")
            return frame

        raise TransportClosed("protocol_error")

    async def incoming(self) -> AsyncIterator[bytes | ClientEvent]:
        while True:
            message = await self._next_message()
            if isinstance(message, _BadMessage):
                continue
            yield message

    # ---- transport interface ----------------------------------------------
    async def accept(self) -> None:
        origin = self._websocket.headers.get("origin")
        if origin not in self._allowed_origins:
            await self._close(CLOSE_ORIGIN_CODE, "origin")
            raise TransportClosed("origin")
        await self._websocket.accept()
        message = await asyncio.wait_for(
            self._next_message(), timeout=START_TIMEOUT_S
        )
        if isinstance(message, _BadMessage) or not isinstance(message, ClientStart):
            await self._close(CLOSE_NO_START_CODE, "no_start")
            raise TransportClosed("no_start")
        self.caller_phone = (message.caller_phone or "").strip() or None

    async def send_audio(self, pcm: bytes, turn_id: int) -> None:
        if self._websocket.application_state != WebSocketState.CONNECTED:
            return
        await self._send_bytes(turn_id, pcm)

    async def send_event(self, event: ServerEvent) -> None:
        if self._websocket.application_state != WebSocketState.CONNECTED:
            return
        await self._send_json(event)

    async def clear_playback(self, turn_id: int) -> None:
        if self._websocket.application_state != WebSocketState.CONNECTED:
            return
        await self.send_event(ServerClear(turn_id=turn_id))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self._websocket.application_state == WebSocketState.DISCONNECTED:
            return
        await self._close(code, reason)
