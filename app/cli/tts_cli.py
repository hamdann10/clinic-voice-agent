"""TTS smoke CLI (SPEC §2.9).

Streams one Malayalam sentence through the Sarvam TTS WebSocket and writes the
raw PCM into a mono WAV file. Prints
``TTS_OK bytes=<n> first_audio_ms=<x> duration_ms=<y>``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import traceback
from pathlib import Path

from app.config import ConfigError, load_clinic_config
from app.settings import Settings
from app.speech.audio_format import AudioFormat, write_wav_pcm
from app.speech.tts_sarvam import SarvamTTSClient, TTSError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tts_cli",
        description="Stream Malayalam TTS to a WAV file.",
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--rate", type=int, choices=(24000, 16000), default=24000
    )
    return parser


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    cfg = load_clinic_config(settings.clinic_config_path)
    fmt = AudioFormat(encoding="linear16", sample_rate=args.rate)
    client = SarvamTTSClient(
        settings.sarvam_api_key.get_secret_value(), cfg, fmt
    )

    async def chunks():
        yield args.text

    pcm_parts: list[bytes] = []
    first_audio_ms: float | None = None
    try:
        await client.warm()
        started = time.perf_counter()
        async for pcm in client.synthesize_stream(chunks()):
            if first_audio_ms is None:
                first_audio_ms = (time.perf_counter() - started) * 1000
            pcm_parts.append(pcm)
    finally:
        await client.aclose()

    pcm = b"".join(pcm_parts)
    if not pcm:
        raise TTSError("no_audio")

    write_wav_pcm(Path(args.out), pcm, fmt)
    duration_ms = fmt.duration_ms(len(pcm))
    first_ms = first_audio_ms if first_audio_ms is not None else -1.0
    print(
        f"TTS_OK bytes={len(pcm)} first_audio_ms={first_ms:.1f} "
        f"duration_ms={duration_ms:.1f}"
    )
    return 0


def _ensure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - best effort on odd consoles
            pass


def _error_payload(exc: Exception) -> dict:
    return {
        "ok": False,
        "error": getattr(exc, "code", "tts_error"),
        "message": str(exc),
    }


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        settings = Settings()
        return asyncio.run(_run(args, settings))
    except (TTSError, ConfigError) as exc:
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
