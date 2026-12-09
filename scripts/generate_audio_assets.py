"""Generate pre-cached Malayalam filler audio and STT fixture WAVs (SPEC §2.6).

Usage:
    python -m scripts.generate_audio_assets [--fixtures] [--force]

Clips are rendered with whatever ``TTS_PROVIDER`` is configured, so the cached
greeting, ``tech_error`` and filler clips use exactly the same voice as live
replies. Filler files are written to
``static/audio/filler_<id>_linear16_24000.wav``. ``--fixtures`` additionally
writes the two 16 kHz WAVs used by the STT CLI and the WebSocket probe.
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
from app.speech.tts_elevenlabs import (
    VOICE_SIMILARITY_BOOST,
    VOICE_STABILITY,
    VOICE_STYLE,
    synthesize_elevenlabs_pcm,
)
from app.speech.tts_sarvam import (
    TTSError,
    TTS_SAMPLE_RATE,
    synthesize_rest_wav,
)

FILLER_AUDIO_DIR = Path("static/audio")
FILLER_SAMPLE_RATE = TTS_SAMPLE_RATE

# Extra "let me check" clips rotated by the pipeline so tool waits sound
# crisp, not breathy. Ids must stay in sync with
# VoiceSession.CHECKING_CLIP_IDS.
CHECKING_FILLERS: tuple[tuple[str, str], ...] = (
    ("checking_1", "ശരി, ഒരു സെക്കന്റ് നോക്കട്ടെ."),
    ("checking_2", "ഒരു നിമിഷം, ചെക്ക് ചെയ്യാം."),
    ("checking_3", "ഓക്കെ, ഒന്ന് നോക്കട്ടെ."),
    ("checking_4", "ശരി, ഇപ്പോൾ നോക്കി പറയാം."),
    ("checking_5", "ഓക്കെ, ഇപ്പോൾ നോക്കാം."),
)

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
        description=(
            "Generate filler and fixture WAVs via the configured "
            "TTS_PROVIDER (sarvam or elevenlabs)."
        ),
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


async def _synthesize_pcm(
    settings: Settings, cfg, text: str, sample_rate: int
) -> bytes:
    """Render one clip with the configured provider; returns raw PCM16."""
    if settings.tts_provider == "elevenlabs":
        api_key = settings.elevenlabs_api_key
        if api_key is None:
            raise TTSError("elevenlabs_api_key_missing")
        # Steady clinic voice: high stability, no stylistic exaggeration, so
        # cached clips match the calm live turns exactly.
        return await synthesize_elevenlabs_pcm(
            api_key.get_secret_value(),
            text,
            settings.elevenlabs_voice_id,
            settings.elevenlabs_model_id,
            sample_rate=sample_rate,
            speed=cfg.speech.tts_pace,
            stability=VOICE_STABILITY,
            similarity_boost=VOICE_SIMILARITY_BOOST,
            style=VOICE_STYLE,
        )
    wav = await synthesize_rest_wav(
        settings.sarvam_api_key.get_secret_value(), text, cfg, sample_rate
    )
    return strip_wav_header(wav)


async def _generate(
    settings: Settings,
    cfg,
    *,
    force: bool,
    fixtures: bool,
) -> int:
    jobs: list[tuple[Path, str, int]] = [
        (
            FILLER_AUDIO_DIR
            / f"filler_{filler.id}_linear16_{FILLER_SAMPLE_RATE}.wav",
            filler.text,
            FILLER_SAMPLE_RATE,
        )
        for filler in cfg.fillers
    ]
    jobs.extend(
        (
            FILLER_AUDIO_DIR
            / f"filler_{filler_id}_linear16_{FILLER_SAMPLE_RATE}.wav",
            text,
            FILLER_SAMPLE_RATE,
        )
        for filler_id, text in CHECKING_FILLERS
    )
    if fixtures:
        jobs.extend(FIXTURES)

    for path, text, sample_rate in jobs:
        if path.exists() and not force:
            print(f"SKIP {path}")
            continue
        pcm = await _synthesize_pcm(settings, cfg, text, sample_rate)
        fmt = AudioFormat(encoding="linear16", sample_rate=sample_rate)
        write_wav_pcm(path, pcm, fmt)
        print(f"WROTE {path} {fmt.duration_ms(len(pcm)):.1f}ms")
    print(f"PROVIDER {settings.tts_provider}")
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
