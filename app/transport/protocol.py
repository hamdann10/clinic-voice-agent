"""Browser <-> FastAPI WebSocket wire contracts (SPEC §2.7)."""

from __future__ import annotations

import struct
from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter


# ---- Client -> Server (JSON text frames) ----

class ClientStart(BaseModel):
    type: Literal["start"]
    sample_rate: Literal[16000]
    encoding: Literal["linear16"]
    client_version: str
    # Optional caller ID supplied by the browser/demo client or telephony leg.
    caller_phone: str | None = None


class ClientStop(BaseModel):
    type: Literal["stop"]


class ClientPlaybackDone(BaseModel):
    type: Literal["playback_done"]
    turn_id: int


ClientEvent = Annotated[
    ClientStart | ClientStop | ClientPlaybackDone,
    Field(discriminator="type"),
]
CLIENT_EVENT_ADAPTER = TypeAdapter(ClientEvent)

# Client -> Server binary frames: raw PCM16LE mono 16 kHz, 20-200 ms per frame
# (640-6400 bytes). Larger -> close 1009.


# ---- Server -> Client (JSON text frames) ----

class ServerSession(BaseModel):
    type: Literal["session"] = "session"
    session_id: str
    output_sample_rate: Literal[24000]
    output_encoding: Literal["linear16"]


class ServerState(BaseModel):
    type: Literal["state"] = "state"
    state: Literal["idle", "listening", "thinking", "speaking"]


class ServerTranscript(BaseModel):
    type: Literal["transcript"] = "transcript"
    role: Literal["user", "assistant"]
    text: str
    final: bool
    turn_id: int


class ServerAudioStart(BaseModel):
    type: Literal["audio_start"] = "audio_start"
    turn_id: int


class ServerAudioEnd(BaseModel):
    type: Literal["audio_end"] = "audio_end"
    turn_id: int


class ServerClear(BaseModel):
    type: Literal["clear"] = "clear"
    turn_id: int


class ServerHangup(BaseModel):
    type: Literal["hangup"] = "hangup"
    reason: str = "completed"


class ServerTool(BaseModel):
    type: Literal["tool"] = "tool"
    name: str
    status: Literal["started", "ok", "error"]


class ServerMetrics(BaseModel):
    type: Literal["metrics"] = "metrics"
    turn_id: int
    stt_ms: float | None
    llm_first_token_ms: float | None
    tool_ms: float | None
    tts_first_audio_ms: float | None
    e2e_ms: float | None


class ServerError(BaseModel):
    type: Literal["error"] = "error"
    code: Literal[
        "stt_unavailable",
        "llm_unavailable",
        "tts_unavailable",
        "store_unavailable",
        "bad_message",
        "session_timeout",
        "internal",
    ]
    message: str
    fatal: bool


ServerEvent = (
    ServerSession
    | ServerState
    | ServerTranscript
    | ServerAudioStart
    | ServerAudioEnd
    | ServerClear
    | ServerHangup
    | ServerTool
    | ServerMetrics
    | ServerError
)


# Server -> Client binary frames: 4-byte little-endian uint32 turn_id header
# + PCM16LE mono 24 kHz payload.

def pack_audio_frame(turn_id: int, pcm: bytes) -> bytes:
    """Prefix ``turn_id`` as a 4-byte little-endian uint32 onto raw PCM."""
    return struct.pack("<I", turn_id) + pcm


def unpack_audio_frame(frame: bytes) -> tuple[int, bytes]:
    """Split a server frame into ``(turn_id, pcm)``; raise ``ValueError`` if too short."""
    if len(frame) < 4:
        raise ValueError("audio frame is missing the turn_id header")
    (turn_id,) = struct.unpack("<I", frame[:4])
    return turn_id, frame[4:]
