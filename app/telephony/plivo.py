"""Plivo bidirectional Audio Streaming adapter (16 kHz linear16 PCM).

Plivo calls our WebSocket with JSON text frames instead of raw binary audio:

* inbound ``media`` frames carry base64 PCM16 at 16 kHz,
* outbound audio must be sent as ``playAudio`` JSON frames at 16 kHz,
* ``clearAudio`` flushes Plivo's buffered playback on barge-in.

The pipeline always produces 24 kHz PCM, so outbound audio is downsampled to
16 kHz here, keeping Plivo's pitch and speed exact without touching the TTS
or filler assets.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
from array import array
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Mapping
from xml.sax.saxutils import escape

from starlette.websockets import (
    WebSocket,
    WebSocketDisconnect,
    WebSocketState,
)

from app.booking.clinic_bot_store import normalize_indian_phone
from app.speech.audio_format import BROWSER_INPUT, BROWSER_OUTPUT
from app.transport.base import AudioTransport, TransportClosed
from app.transport.protocol import ClientEvent, ServerEvent

logger = logging.getLogger(__name__)

PLIVO_CONTENT_TYPE = "audio/x-l16"
PLIVO_SAMPLE_RATE = 16000
SOURCE_SAMPLE_RATE = 24000
START_TIMEOUT_S = 5.0


def _ascii(value: object) -> str:
    """ASCII-safe, length-capped text for logs (call metadata is external)."""
    text = " ".join(str(value or "").split())
    return text.encode("ascii", "replace").decode("ascii")[:120]


def build_answer_xml(ws_url: str) -> str:
    """Return the Plivo XML that opens a bidirectional 16 kHz audio stream.

    ``bidirectional="true"`` implies both media tracks, so ``audioTrack`` is
    intentionally absent (Plivo rejects the combination).
    """
    safe_url = escape(str(ws_url or ""))
    return (
        "<Response>"
        '<Stream bidirectional="true" keepCallAlive="true" '
        'contentType="audio/x-l16;rate=16000" '
        'noiseCancellation="true" noiseCancellationLevel="85">'
        f"{safe_url}"
        "</Stream>"
        "</Response>"
    )


def _samples_from_pcm(pcm: bytes) -> array:
    """Decode little-endian PCM16 bytes into an ``array('h')``."""
    usable = len(pcm) - (len(pcm) % 2)
    samples = array("h")
    if usable:
        samples.frombytes(pcm[:usable])
        if sys.byteorder == "big":
            samples.byteswap()
    return samples


def _pcm_from_samples(samples: array) -> bytes:
    """Encode an ``array('h')`` as little-endian PCM16 bytes."""
    if sys.byteorder == "big":
        copy = array("h", samples)
        copy.byteswap()
        return copy.tobytes()
    return samples.tobytes()


class _Downsampler24kTo16k:
    """Stateful linear-interpolation 24 kHz -> 16 kHz mono PCM16 downsampler.

    Keeping the fractional phase and the last input sample across chunks avoids
    clicks and the pitch drift a per-chunk reset would cause.
    """

    STEP = SOURCE_SAMPLE_RATE / PLIVO_SAMPLE_RATE  # 1.5 input samples per output

    def __init__(self) -> None:
        self._buffer = array("h")
        self._position = 0.0
        self._odd_byte = b""

    def process(self, pcm: bytes) -> bytes:
        data = self._odd_byte + pcm if self._odd_byte else pcm
        usable = len(data) - (len(data) % 2)
        self._odd_byte = data[usable:]
        if usable:
            combined = self._buffer + _samples_from_pcm(data[:usable])
        else:
            combined = self._buffer
        if len(combined) < 2:
            self._buffer = combined
            return b""

        out = array("h")
        position = self._position
        last = len(combined) - 1
        while position < last:
            lower = int(position)
            fraction = position - lower
            if fraction:
                value = combined[lower] + (
                    combined[lower + 1] - combined[lower]
                ) * fraction
                out.append(int(value))
            else:
                out.append(combined[lower])
            position += self.STEP

        base = int(position)
        self._position = position - base
        self._buffer = combined[base:]
        return _pcm_from_samples(out)


def resample_24k_to_16k(pcm24k: bytes) -> bytes:
    """Downsample one PCM16 mono 24 kHz buffer to 16 kHz (same duration)."""
    if not pcm24k:
        return b""
    return _Downsampler24kTo16k().process(pcm24k)


def _extra_header_from(extra: object) -> str:
    """Read ``From`` from Plivo's ``extra_headers`` dict or list shapes."""
    if isinstance(extra, dict):
        for key in ("From", "from", "X-From", "x-from"):
            value = extra.get(key)
            if value:
                return str(value)
        return ""
    if isinstance(extra, list):
        for item in extra:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("key") or "").casefold()
            if name in ("from", "x-from"):
                return str(item.get("value") or "")
    return ""


@dataclass(frozen=True)
class PlivoStart:
    """Metadata from Plivo's ``start`` event."""

    stream_id: str = ""
    call_id: str = ""
    caller_phone: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


def parse_start_event(
    payload: Mapping[str, Any],
    query: Mapping[str, Any] | None = None,
) -> PlivoStart:
    """Extract stream/call IDs and the normalized caller number."""
    nested = payload.get("start")
    start = nested if isinstance(nested, Mapping) else payload
    stream_id = str(
        start.get("streamId") or payload.get("streamId") or ""
    ).strip()
    call_id = str(start.get("callId") or payload.get("callId") or "").strip()

    raw_from = _extra_header_from(start.get("extra_headers"))
    if not raw_from:
        raw_from = _extra_header_from(payload.get("extra_headers"))
    if not raw_from:
        raw_from = str(
            start.get("from") or payload.get("from") or ""
        ).strip()
    query = query or {}
    if not raw_from:
        raw_from = str(
            query.get("caller")
            or query.get("From")
            or query.get("from")
            or ""
        ).strip()

    return PlivoStart(
        stream_id=stream_id,
        call_id=call_id,
        caller_phone=normalize_indian_phone(raw_from),
        payload=dict(payload),
    )


async def wait_for_plivo_start(
    websocket: WebSocket, timeout: float = START_TIMEOUT_S
) -> PlivoStart:
    """Consume frames until Plivo's ``start`` event arrives."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TransportClosed("plivo_start_timeout")
        try:
            message = await asyncio.wait_for(
                websocket.receive(), timeout=remaining
            )
        except asyncio.TimeoutError as exc:
            raise TransportClosed("plivo_start_timeout") from exc
        except WebSocketDisconnect as exc:
            raise TransportClosed("disconnected") from exc
        if message.get("type") == "websocket.disconnect":
            raise TransportClosed("disconnected")
        text = message.get("text")
        if not text:
            continue
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("event") == "start":
            query = getattr(websocket, "query_params", None) or {}
            return parse_start_event(payload, query)


class PlivoMediaTransport(AudioTransport):
    """One Plivo call: JSON audio frames in, JSON ``playAudio`` frames out."""

    input_format = BROWSER_INPUT   # 16 kHz linear16, Plivo's inbound stream
    output_format = BROWSER_OUTPUT  # 24 kHz pipeline output, downsampled on send

    def __init__(
        self, websocket: WebSocket, start: PlivoStart | None = None
    ) -> None:
        self._websocket = websocket
        self._start = start
        self._send_lock = asyncio.Lock()
        self._downsampler = _Downsampler24kTo16k()
        self._closed = False
        self.caller_phone = start.caller_phone if start else None
        self._stream_id = start.stream_id if start else ""
        self.call_id = start.call_id if start else ""

    @property
    def stream_id(self) -> str:
        """Vobiz/Plivo stream ID echoed on every outbound frame."""
        return self._stream_id

    # ---- low-level sends --------------------------------------------------
    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._send_lock:
            if self._closed:
                return
            try:
                await self._websocket.send_json(payload)
            except Exception:  # noqa: BLE001 - a dead call must not crash us
                self._closed = True

    # ---- transport interface ----------------------------------------------
    async def accept(self) -> None:
        if self._websocket.application_state == WebSocketState.CONNECTING:
            await self._websocket.accept()
        if self._start is None:
            self._start = await wait_for_plivo_start(self._websocket)
            self.caller_phone = self._start.caller_phone
            self._stream_id = self._start.stream_id
            self.call_id = self._start.call_id

    def _remember_start(self, payload: Mapping[str, Any]) -> None:
        query = getattr(self._websocket, "query_params", None) or {}
        start = parse_start_event(payload, query)
        if not self._start:
            self._start = start
            self.caller_phone = start.caller_phone
            self._stream_id = start.stream_id
            self.call_id = start.call_id

    async def incoming(self) -> AsyncIterator[bytes | ClientEvent]:
        while True:
            try:
                message = await self._websocket.receive()
            except WebSocketDisconnect as exc:
                # Vobiz/Plivo may close the socket without a stop JSON frame.
                logger.info(
                    "plivo_socket_closed call_id=%s code=%s",
                    _ascii(self.call_id),
                    exc.code,
                )
                raise TransportClosed("disconnected") from exc
            if message.get("type") == "websocket.disconnect":
                logger.info(
                    "plivo_socket_closed call_id=%s code=%s",
                    _ascii(self.call_id),
                    message.get("code", 1000),
                )
                raise TransportClosed("disconnected")
            text = message.get("text")
            if not text:
                continue
            try:
                payload = json.loads(text)
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            event = payload.get("event")
            if event == "media":
                media = payload.get("media")
                if not isinstance(media, dict):
                    continue
                # Bidirectional streams can echo our own outbound track back;
                # feeding it to STT would make the agent hear itself.
                if str(media.get("track") or "").casefold() == "outbound":
                    continue
                encoded = media.get("payload") or ""
                if not encoded:
                    continue
                try:
                    pcm = base64.b64decode(str(encoded))
                except (TypeError, ValueError):
                    continue
                if pcm:
                    yield pcm
            elif event == "start":
                self._remember_start(payload)
            elif event == "stop":
                logger.info(
                    "plivo_stream_stop call_id=%s", _ascii(self.call_id)
                )
                raise TransportClosed("stop")

    async def send_audio(self, pcm: bytes, turn_id: int) -> None:
        if self._closed or not pcm:
            return
        pcm16k = self._downsampler.process(pcm)
        if not pcm16k:
            return
        await self._send_json(
            {
                "event": "playAudio",
                "streamId": self._stream_id,
                "media": {
                    "contentType": PLIVO_CONTENT_TYPE,
                    "sampleRate": PLIVO_SAMPLE_RATE,
                    "payload": base64.b64encode(pcm16k).decode("ascii"),
                },
            }
        )

    async def send_event(self, event: ServerEvent) -> None:
        """Plivo/Vobiz has no control-event channel; state lives in the call."""
        return

    async def clear_playback(self, turn_id: int) -> None:
        """Barge-in: ask Vobiz/Plivo to drop audio already buffered."""
        await self._send_json(
            {"event": "clearAudio", "streamId": self._stream_id}
        )

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self._closed and self._websocket.application_state == (
            WebSocketState.DISCONNECTED
        ):
            return
        self._closed = True
        try:
            await self._websocket.close(code=code, reason=reason or "")
        except Exception:  # noqa: BLE001 - closing a dead socket is best effort
            pass
