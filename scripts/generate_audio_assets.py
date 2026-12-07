"""Generate pre-cached Malayalam filler audio and STT fixture WAVs (SPEC §2.6).

Usage:
    python -m scripts.generate_audio_assets [--fixtures] [--force]

Filler files are written to ``static/audio/filler_<id>_linear16_24000.wav``.
``--fixtures`` additionally writes the two 16 kHz WAVs used by the STT CLI and
the WebSocket probe.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from pathlib import Path

from app.config import ConfigError, load_clinic_config
from app.settings import Settings
from app.speech.audio_format import AudioFormat, strip_wav_header, write_wav_pcm
from app.speech.tts_sarvam import (
    TTSError,
    TTS_SAMPLE_RATE,
    synthesize_rest_wav,
)

FILLER_AUDIO_DIR = Path("static/audio")
FILLER_SAMPLE_RATE = TTS_SAMPLE_RATE

FIXTURES: tuple[tuple[Path, str, int], ...] = (
    (
        Path("tests/fixtures/ml_booking_request_16k.wav"),
        "നാളെ രാവിലെ ഡോക്ടർ അനിൽ കുമാറിനെ കാണാൻ ഒരു appointment വേണം.",
        16000,
    ),
    (
        Path("tests/fixtures/ml_interrupt_16k.wav"),
        "ഒരു മിനിറ്റ്, വൈകുന്നേരം പറ്റുമോ?",
        16000,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generate_audio_assets",
        description="Generate filler and fixture WAVs via Sarvam REST TTS.",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="also write tests/fixtures/ml_*_16k.wav",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files",
    )
    return parser


async def _generate(
    settings: Settings,
    cfg,
    *,
    force: bool,
    fixtures: bool,
) -> int:
    api_key = settings.sarvam_api_key.get_secret_value()
    jobs: list[tuple[Path, str, int]] = [
        (
            FILLER_AUDIO_DIR
            / f"filler_{filler.id}_linear16_{FILLER_SAMPLE_RATE}.wav",
            filler.text,
            FILLER_SAMPLE_RATE,
        )
        for filler in cfg.fillers
    ]
    if fixtures:
        jobs.extend(FIXTURES)

    for path, text, sample_rate in jobs:
        if path.exists() and not force:
            print(f"SKIP {path}")
            continue
        wav = await synthesize_rest_wav(
            api_key, text, cfg, sample_rate
        )
        pcm = strip_wav_header(wav)
        fmt = AudioFormat(encoding="linear16", sample_rate=sample_rate)
        write_wav_pcm(path, pcm, fmt)
        print(f"WROTE {path} {fmt.duration_ms(len(pcm)):.1f}ms")
    return 0


def _ensure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - best effort on odd consoles
            pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        settings = Settings()
        cfg = load_clinic_config(settings.clinic_config_path)
        return asyncio.run(
            _generate(
                settings, cfg, force=args.force, fixtures=args.fixtures
            )
        )
    except (TTSError, ConfigError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "generate_failed",
                    "message": str(exc),
                },
                ensure_ascii=False,
            )
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "generate_failed",
                    "message": str(exc),
                },
                ensure_ascii=False,
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
