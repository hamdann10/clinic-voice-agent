"""Transport abstraction shared by the browser and future telephony adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.speech.audio_format import AudioFormat


class TransportClosed(Exception):
    """Raised by transports when the session must stop (fatal protocol error)."""


class AudioTransport(ABC):
    """One caller connection.

    Phase 2 telephony adapters (Exotel/Plivo, 8 kHz mulaw/linear16) implement this
    same ABC; the orchestrator never touches transport-specific framing.
    """

    input_format: AudioFormat
    output_format: AudioFormat

    @abstractmethod
    async def accept(self) -> None:
        """Handshake; raises TransportClosed when it cannot continue."""
        ...

    @abstractmethod
    def incoming(self) -> AsyncIterator[bytes | ClientEvent]:
        """Yield caller audio (input_format) bytes or control events."""
        ...

    @abstractmethod
    async def send_audio(self, pcm: bytes, turn_id: int) -> None:
        """Send output_format bytes, tagged with ``turn_id``."""
        ...

    @abstractmethod
    async def send_event(self, event: ServerEvent) -> None:
        """Send one server->client JSON control event."""
        ...

    @abstractmethod
    async def clear_playback(self, turn_id: int) -> None:
        """Stop caller-side playback ASAP (e.g. on barge-in)."""
        ...

    @abstractmethod
    async def close(self, code: int = 1000, reason: str = "") -> None:
        """Close the transport."""
        ...

    # All send_* methods on a closed transport: silently no-op (never raise into the pipeline).
