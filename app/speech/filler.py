"""Pre-cached Malayalam filler audio (SPEC §2.6).

Filler clips are generated once by ``scripts/generate_audio_assets.py`` and
loaded into memory at startup. Each transport format gets its own files, so
there is never any runtime resampling.
"""

from __future__ import annotations

from pathlib import Path

from app.speech.audio_format import AudioFormat, read_wav_pcm


def filler_path(
    audio_dir: Path, filler_id: str, fmt: AudioFormat
) -> Path:
    return audio_dir / f"filler_{filler_id}_{fmt.encoding}_{fmt.sample_rate}.wav"


class FillerBank:
    def __init__(self, audio_dir: Path, fmt: AudioFormat) -> None:
        self._audio_dir = Path(audio_dir)
        self._fmt = fmt
        self._clips: dict[str, bytes] = {}

    def load(self, required_ids: list[str]) -> None:
        for filler_id in required_ids:
            path = filler_path(self._audio_dir, filler_id, self._fmt)
            if not path.exists():
                raise FileNotFoundError(
                    f"run scripts/generate_audio_assets.py: missing {path}"
                )
            pcm, fmt = read_wav_pcm(path)
            if fmt != self._fmt:
                raise ValueError(
                    f"{path} is {fmt.encoding}@{fmt.sample_rate}, expected "
                    f"{self._fmt.encoding}@{self._fmt.sample_rate}"
                )
            self._clips[filler_id] = pcm

    def get(self, filler_id: str) -> bytes:
        """Return raw PCM for ``filler_id``; raises ``KeyError`` if not loaded."""
        return self._clips[filler_id]
