import base64
import json
from urllib.parse import parse_qs, urlparse

from app.speech.audio_format import BROWSER_INPUT, BROWSER_OUTPUT, AudioFormat
from app.speech.stt_sarvam import (
    STTFailure,
    STTFinal,
    STTPartial,
    STTSpeechEnded,
    STTSpeechStarted,
    build_stt_url,
    parse_stt_message,
)
from app.speech.tts_sarvam import build_tts_config_message, parse_tts_message


def test_tts_config_message_matches_spec(cfg):
    message = build_tts_config_message(cfg, BROWSER_OUTPUT)

    assert message == {
        "type": "config",
        "data": {
            "language_code": "ml-IN",
            "speaker": "priya",
            "pace": 1.02,
            "temperature": 0.65,
            "pitch": -0.05,
            "speech_sample_rate": "24000",
            "output_audio_codec": "linear16",
            "enable_preprocessing": True,
            "min_buffer_size": 30,
            "max_chunk_length": 150,
        },
    }


def test_tts_config_sample_rate_is_a_string(cfg):
    data = build_tts_config_message(cfg, BROWSER_OUTPUT)["data"]

    assert data["speech_sample_rate"] == "24000"
    assert isinstance(data["speech_sample_rate"], str)


def test_tts_config_uses_format_codec_and_fixed_rate(cfg):
    fmt = AudioFormat(encoding="mulaw", sample_rate=8000)
    data = build_tts_config_message(cfg, fmt)["data"]

    assert data["output_audio_codec"] == "mulaw"
    assert data["speech_sample_rate"] == "24000"


def test_tts_audio_message_decodes_base64():
    payload = b"\x00\x01\x02\x03\xff"
    raw = json.dumps(
        {
            "type": "audio",
            "data": {
                "audio": base64.b64encode(payload).decode("ascii"),
                "content_type": "audio/wav",
            },
        }
    )

    kind, decoded = parse_tts_message(raw)

    assert kind == "audio"
    assert decoded == payload


def test_tts_final_event_maps_to_final():
    raw = json.dumps(
        {
            "type": "event",
            "data": {
                "event_type": "final",
                "message": "Final audio chunk generated",
            },
        }
    )

    assert parse_tts_message(raw) == ("final", None)


def test_tts_error_maps_to_error():
    raw = json.dumps(
        {
            "type": "error",
            "data": {
                "message": "bad request",
                "code": 400,
                "details": {},
                "request_id": "req_1",
            },
        }
    )

    kind, payload = parse_tts_message(raw)

    assert kind == "error"
    assert payload == "400: bad request"


def test_tts_unknown_and_malformed_messages_are_ignored():
    started = json.dumps(
        {"type": "event", "data": {"event_type": "started"}}
    )

    assert parse_tts_message(started) == ("other", "started")
    assert parse_tts_message("not json") == ("other", None)
    assert parse_tts_message(json.dumps({"type": "audio", "data": {}})) == (
        "other",
        None,
    )
    assert parse_tts_message(
        json.dumps({"type": "audio", "data": {"audio": "!!!"}})
    ) == ("other", None)


def test_stt_url_contains_required_parameters(cfg):
    url = build_stt_url(cfg, BROWSER_INPUT)

    assert "model=saaras%3Av4" in url
    assert "mode=codemix" in url
    assert "language_code=ml-IN" in url
    assert "sample_rate=16000" in url
    assert "stream_type=fast" in url
    assert "endpointing=vad" in url
    assert "keyterms=%5B" in url

    query = parse_qs(urlparse(url).query)
    assert json.loads(query["keyterms"][0]) == cfg.keyterms


def test_stt_speech_start_and_end_parse():
    start = json.dumps(
        {
            "event": "vad.speech_start",
            "utterance_idx": 2,
            "confidence": 0.95,
        }
    )
    end = json.dumps(
        {"event": "vad.speech_end", "utterance_idx": 2, "confidence": 0.9}
    )

    assert parse_stt_message(start) == STTSpeechStarted(2)
    assert parse_stt_message(end) == STTSpeechEnded(2)


def test_stt_partial_and_final_parse():
    partial = json.dumps(
        {
            "event": "transcript.partial",
            "utterance_idx": 0,
            "text": "നാളെ രാവിലെ",
        }
    )
    final = json.dumps(
        {
            "event": "transcript.final",
            "utterance_idx": 0,
            "text": "നാളെ രാവിലെ appointment വേണം",
        }
    )

    assert parse_stt_message(partial) == STTPartial(0, "നാളെ രാവിലെ")
    assert parse_stt_message(final) == STTFinal(
        0, "നാളെ രാവിലെ appointment വേണം"
    )


def test_stt_session_begin_is_ignored():
    raw = json.dumps(
        {
            "event": "session.begin",
            "request_id": "req_1",
            "config": {"model": "saaras:v4"},
        }
    )

    assert parse_stt_message(raw) is None
    assert parse_stt_message(json.dumps({"event": "pong"})) is None
    assert parse_stt_message("not json") is None


def test_stt_fatal_error_parses():
    raw = json.dumps(
        {
            "event": "error",
            "code": "invalid_config",
            "message": "unsupported sample_rate",
            "is_fatal": True,
        }
    )

    event = parse_stt_message(raw)

    assert event == STTFailure(
        code="invalid_config",
        message="unsupported sample_rate",
        fatal=True,
    )
    assert event.fatal is True
