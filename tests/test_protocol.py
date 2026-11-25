import json

import pytest
from pydantic import ValidationError

from app.transport.protocol import (
    CLIENT_EVENT_ADAPTER,
    ClientPlaybackDone,
    ClientStart,
    ClientStop,
    ServerAudioEnd,
    ServerAudioStart,
    ServerClear,
    ServerError,
    ServerMetrics,
    ServerSession,
    ServerState,
    ServerTool,
    ServerTranscript,
    pack_audio_frame,
    unpack_audio_frame,
)


def test_client_start_parses_through_adapter():
    event = CLIENT_EVENT_ADAPTER.validate_python(
        {
            "type": "start",
            "sample_rate": 16000,
            "encoding": "linear16",
            "client_version": "0.1.0",
        }
    )

    assert isinstance(event, ClientStart)
    assert event.sample_rate == 16000
    assert event.encoding == "linear16"
    assert event.client_version == "0.1.0"


def test_client_stop_parses_through_adapter():
    event = CLIENT_EVENT_ADAPTER.validate_python({"type": "stop"})

    assert isinstance(event, ClientStop)


def test_client_playback_done_parses_through_adapter():
    event = CLIENT_EVENT_ADAPTER.validate_python(
        {"type": "playback_done", "turn_id": 3}
    )

    assert isinstance(event, ClientPlaybackDone)
    assert event.turn_id == 3


def test_unknown_client_event_type_is_rejected():
    with pytest.raises(ValidationError):
        CLIENT_EVENT_ADAPTER.validate_python({"type": "not_a_real_type"})


def test_audio_frame_round_trips_turn_id_and_pcm():
    turn_id, pcm = unpack_audio_frame(pack_audio_frame(7, b"\x01\x02\x03\x04"))

    assert turn_id == 7
    assert pcm == b"\x01\x02\x03\x04"


def test_unpack_audio_frame_requires_header():
    with pytest.raises(ValueError):
        unpack_audio_frame(b"\x00\x00")


def test_server_models_serialize_their_type_literal():
    session = ServerSession(
        session_id="sess_123", output_sample_rate=24000, output_encoding="linear16"
    )
    assert json.loads(session.model_dump_json())["type"] == "session"

    state = ServerState(state="listening")
    assert json.loads(state.model_dump_json())["type"] == "state"

    transcript = ServerTranscript(
        role="user", text="നമസ്കാരം", final=True, turn_id=1
    )
    assert json.loads(transcript.model_dump_json())["type"] == "transcript"

    audio_start = ServerAudioStart(turn_id=1)
    assert json.loads(audio_start.model_dump_json())["type"] == "audio_start"

    audio_end = ServerAudioEnd(turn_id=1)
    assert json.loads(audio_end.model_dump_json())["type"] == "audio_end"

    clear = ServerClear(turn_id=1)
    assert json.loads(clear.model_dump_json())["type"] == "clear"

    tool = ServerTool(name="check_availability", status="ok")
    assert json.loads(tool.model_dump_json())["type"] == "tool"

    metrics = ServerMetrics(
        turn_id=1,
        stt_ms=12.5,
        llm_first_token_ms=30.0,
        tool_ms=0.0,
        tts_first_audio_ms=40.0,
        e2e_ms=55.0,
    )
    assert json.loads(metrics.model_dump_json())["type"] == "metrics"

    error = ServerError(code="stt_unavailable", message="socket dropped", fatal=True)
    assert json.loads(error.model_dump_json())["type"] == "error"
