"""Audio format helpers shared by every speech and transport component.

Everything in the pipeline speaks raw PCM. WAV headers only exist on disk
(generated assets) and occasionally on Sarvam TTS chunks, so this module owns
the one place where sample-rate math and RIFF stripping live.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class AudioFormat(BaseModel, frozen=True):
    """A mono PCM stream description."""

    encoding: Literal["linear16", "mulaw"]
    sample_rate: Literal[8000, 16000, 22050, 24000]
    channels: Literal[1] = 1

    @property
    def bytes_per_sample(self) -> int:
        return 2 if self.encoding == "linear16" else 1

    def bytes_for_ms(self, ms: int) -> int:
        samples = self.sample_rate * ms // 1000
        return samples * self.bytes_per_sample * self.channels

    def duration_ms(self, n_bytes: int) -> float:
        samples = n_bytes / (self.bytes_per_sample * self.channels)
        return samples / self.sample_rate * 1000


BROWSER_INPUT = AudioFormat(encoding="linear16", sample_rate=16000)
BROWSER_OUTPUT = AudioFormat(encoding="linear16", sample_rate=24000)


def strip_wav_header(data: bytes) -> bytes:
    """Return the raw PCM payload of a RIFF/WAVE buffer, or ``data`` unchanged."""
    if len(data) < 12 or data[:4] != b"RIFF":
        return data

    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        payload_start = offset + 8
        if chunk_id == b"data":
            end = min(payload_start + chunk_size, len(data))
            return data[payload_start:end]
        # RIFF chunks are word-aligned: odd sizes carry one pad byte.
        offset = payload_start + chunk_size + (chunk_size & 1)
    return data


def read_wav_pcm(path: Path) -> tuple[bytes, AudioFormat]:
    """Read a mono 16-bit PCM WAV file into raw bytes plus its format."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"{path} is not mono 16-bit PCM")
        fmt = AudioFormat(
            encoding="linear16", sample_rate=wav.getframerate()
        )
        pcm = wav.readframes(wav.getnframes())
    return pcm, fmt


def write_wav_pcm(path: Path, pcm: bytes, fmt: AudioFormat) -> None:
    """Write raw linear16 PCM to a mono WAV file."""
    if fmt.encoding != "linear16":
        raise ValueError("write_wav_pcm only supports linear16")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(fmt.channels)
        wav.setsampwidth(fmt.bytes_per_sample)
        wav.setframerate(fmt.sample_rate)
        wav.writeframes(pcm)


def chunk_bytes(data: bytes, chunk_size: int) -> list[bytes]:
    """Split ``data`` into fixed-size chunks, keeping the final partial chunk."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]


def silence(fmt: AudioFormat, ms: int) -> bytes:
    """Return ``ms`` of digital silence in ``fmt``."""
    n_bytes = fmt.bytes_for_ms(ms)
    return b"\xff" * n_bytes if fmt.encoding == "mulaw" else b"\x00" * n_bytes
