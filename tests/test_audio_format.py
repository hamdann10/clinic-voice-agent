import wave

import pytest

from app.speech.audio_format import (
    BROWSER_INPUT,
    BROWSER_OUTPUT,
    AudioFormat,
    chunk_bytes,
    read_wav_pcm,
    silence,
    strip_wav_header,
    write_wav_pcm,
)


def test_bytes_per_sample():
    assert BROWSER_INPUT.bytes_per_sample == 2
    assert AudioFormat(encoding="mulaw", sample_rate=8000).bytes_per_sample == 1


def test_bytes_for_ms_100():
    assert BROWSER_INPUT.bytes_for_ms(100) == 3200
    assert BROWSER_OUTPUT.bytes_for_ms(100) == 4800


def test_duration_ms_round_trip():
    assert BROWSER_INPUT.duration_ms(3200) == pytest.approx(100.0)
    assert BROWSER_OUTPUT.duration_ms(4800) == pytest.approx(100.0)


def test_strip_wav_header_round_trips_write_wav_pcm(tmp_path):
    pcm = bytes(range(256)) * 4
    path = tmp_path / "sample.wav"
    write_wav_pcm(path, pcm, BROWSER_INPUT)

    assert strip_wav_header(path.read_bytes()) == pcm


def test_strip_wav_header_returns_non_riff_unchanged():
    raw = b"\x00\x01\x02not a riff file"
    assert strip_wav_header(raw) == raw


def test_silence_is_1500ms_of_zeros():
    pcm = silence(BROWSER_INPUT, 1500)
    assert len(pcm) == 48000
    assert pcm == b"\x00" * 48000


def test_mulaw_silence_uses_ff_bytes():
    fmt = AudioFormat(encoding="mulaw", sample_rate=8000)
    pcm = silence(fmt, 100)
    assert len(pcm) == 800
    assert pcm == b"\xff" * 800


def test_chunk_bytes_keeps_last_partial_chunk():
    assert chunk_bytes(b"abcdef", 4) == [b"abcd", b"ef"]
    assert chunk_bytes(b"abcdefgh", 4) == [b"abcd", b"efgh"]
    assert chunk_bytes(b"", 4) == []


def test_read_wav_pcm_returns_pcm_and_format(tmp_path):
    pcm = b"\x01\x02" * 1600
    path = tmp_path / "input.wav"
    write_wav_pcm(path, pcm, BROWSER_INPUT)

    read_pcm, fmt = read_wav_pcm(path)

    assert read_pcm == pcm
    assert fmt == BROWSER_INPUT


def test_read_wav_pcm_rejects_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00" * 400)

    with pytest.raises(ValueError):
        read_wav_pcm(path)


def test_read_wav_pcm_rejects_8_bit(tmp_path):
    path = tmp_path / "eightbit.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(16000)
        wav.writeframes(b"\x80" * 400)

    with pytest.raises(ValueError):
        read_wav_pcm(path)


def test_write_wav_pcm_rejects_mulaw(tmp_path):
    with pytest.raises(ValueError):
        write_wav_pcm(
            tmp_path / "bad.wav",
            b"\x00" * 100,
            AudioFormat(encoding="mulaw", sample_rate=8000),
        )
