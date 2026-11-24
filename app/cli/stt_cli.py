"""STT smoke CLI (SPEC §2.9).

Streams a 16 kHz mono WAV into the Sarvam realtime STT WebSocket in
real-time-paced 100 ms frames, followed by 1.5 s of silence. Prints
``PARTIAL: ...`` lines, then ``FINAL: <text>`` and ``STT_OK utterances=<n>``.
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
from app.speech.audio_format import (
    chunk_bytes,
    read_wav_pcm,
    silence,
)
from app.speech.stt_sarvam import (
    SarvamSTTClient,
    STTFailure,
    STTFinal,
    STTPartial,
)

FRAME_MS = 100
TRAILING_SILENCE_MS = 1500
OVERALL_TIMEOUT_S = 30.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stt_cli",
        description="Stream a WAV file through Sarvam realtime STT.",
    )
    parser.add_argument("--wav", required=True)
    return parser


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    cfg = load_clinic_config(settings.clinic_config_path)
    pcm, fmt = read_wav_pcm(Path(args.wav))
    if fmt.sample_rate not in (8000, 16000):
        raise ValueError(
            f"unsupported WAV sample rate {fmt.sample_rate}; use 8 kHz or 16 kHz"
        )

    client = SarvamSTTClient(
        settings.sarvam_api_key.get_secret_value(), cfg, fmt
    )
    finals: list[str] = []
    failure: STTFailure | None = None
    done = asyncio.Event()
    frame_bytes = fmt.bytes_for_ms(FRAME_MS)

    async def send() -> None:
        for block in chunk_bytes(pcm, frame_bytes):
            if done.is_set():
                break
            await client.send_audio(block)
            await asyncio.sleep(FRAME_MS / 1000)
        for block in chunk_bytes(
            silence(fmt, TRAILING_SILENCE_MS), frame_bytes
        ):
            if done.is_set():
                break
            await client.send_audio(block)
            await asyncio.sleep(FRAME_MS / 1000)
        try:
            await asyncio.wait_for(done.wait(), 10.0)
        except asyncio.TimeoutError:
            pass

    async def receive() -> None:
        nonlocal failure
        async for event in client.events():
            if isinstance(event, STTPartial):
                print(f"PARTIAL: {event.text}", flush=True)
            elif isinstance(event, STTFinal):
                finals.append(event.text)
                print(f"FINAL: {event.text}", flush=True)
                done.set()
                return
            elif isinstance(event, STTFailure):
                failure = event
                if event.fatal:
                    done.set()
                    return

    await client.connect()
    try:
        await asyncio.wait_for(
            asyncio.gather(send(), receive()), OVERALL_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        print("STT_FAIL timeout")
        return 1
    finally:
        await client.close()

    if failure is not None and failure.fatal:
        print(f"STT_FAIL {failure.code}: {failure.message}")
        return 1
    if not finals:
        print("STT_FAIL no_transcript")
        return 1
    print(f"STT_OK utterances={len(finals)}")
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
        "error": getattr(exc, "code", "stt_error"),
        "message": str(exc),
    }


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        settings = Settings()
        return asyncio.run(_run(args, settings))
    except (ConfigError, ValueError) as exc:
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
