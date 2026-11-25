"""WebSocket end-to-end probe CLI (SPEC §2.9, Step 4.3).

Acts as a fake browser: opens the browser WebSocket with the loopback origin,
sends ``ClientStart``, waits for the greeting ``audio_end(0)``, then streams a
Malayalam WAV in real-time-paced 100 ms frames plus trailing silence, and
asserts the server-side turn lifecycle.

Prints ``PROBE PASS e2e_ms=<n>`` (or ``PROBE PASS barge_in=true``) and exits 0 on
pass; prints ``PROBE FAIL <reason>`` and exits 1 on handled failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

import websockets

from app.config import ConfigError, load_clinic_config
from app.speech.audio_format import AudioFormat, chunk_bytes, read_wav_pcm, silence
from app.settings import Settings
from app.transport.protocol import unpack_audio_frame

FRAME_MS = 100
TRAILING_SILENCE_MS = 2000
PROBE_TIMEOUT_S = 25.0
E2E_LIMIT_MS = 4000
BARGE_IN_DELAY_S = 0.8
CLIENT_VERSION = "0.1.0"
ORIGIN = "http://127.0.0.1:8000"
DEFAULT_WS_URL = "ws://127.0.0.1:8000/ws"
REPORT_FIELDS = (
    "stt_ms",
    "llm_first_token_ms",
    "tool_ms",
    "tts_first_audio_ms",
    "e2e_ms",
)
REPORT_TURNS = 20


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ws_probe",
        description="End-to-end probe of the /ws browser voice pipeline.",
    )
    parser.add_argument(
        "--wav", default=None, help="16 kHz mono booking WAV"
    )
    parser.add_argument(
        "--barge-in-wav",
        default=None,
        help="interrupt WAV streamed after the first turn-1 audio frame",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_WS_URL,
        help="browser WebSocket URL (default ws://127.0.0.1:8000/ws)",
    )
    parser.add_argument(
        "--expect-tool",
        default=None,
        metavar="NAME",
        help="fail unless ServerTool(name, status=ok) is received",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="print p50/p90 latency report from LATENCY_LOG_PATH",
    )
    return parser


def _turn_id(data: dict) -> int:
    """Parse ``turn_id`` without treating 0 as missing (``0 or -1`` bug)."""
    raw = data.get("turn_id")
    return int(raw) if raw is not None else -1


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    load_clinic_config(settings.clinic_config_path)
    pcm, fmt = read_wav_pcm(Path(args.wav))
    frame_bytes = fmt.bytes_for_ms(FRAME_MS)
    barge_pcm = b""
    barge_fmt = fmt
    barge_frame_bytes = frame_bytes
    barge_mode = args.barge_in_wav is not None
    if barge_mode:
        barge_pcm, barge_fmt = read_wav_pcm(Path(args.barge_in_wav))
        barge_frame_bytes = barge_fmt.bytes_for_ms(FRAME_MS)

    states: list[str] = []
    user_finals: list[str] = []
    assistant_final: str | None = None
    audio_ends: list[int] = []
    turn1_frames = 0
    saw_thinking = False
    saw_speaking = False
    metrics_event: dict | None = None
    error_events: list[str] = []
    barge_clear_turn: int | None = None
    barge_frames_ge_2 = 0
    barge_task: asyncio.Task | None = None
    barge_triggered = False
    barge_cleared = asyncio.Event()
    greeting_done = asyncio.Event()
    send_done = asyncio.Event()
    first_turn1_mono: float | None = None
    tools_ok: list[str] = []

    async def receive_loop(ws) -> None:
        nonlocal assistant_final, metrics_event, barge_clear_turn, barge_frames_ge_2
        nonlocal saw_thinking, saw_speaking, barge_triggered, first_turn1_mono, turn1_frames
        async for message in ws:
            if isinstance(message, str):
                data = json.loads(message)
                msg_type = data.get("type")
                if msg_type == "state":
                    state_value = str(data.get("state") or "")
                    states.append(state_value)
                    if state_value == "thinking":
                        saw_thinking = True
                    elif state_value == "speaking":
                        saw_speaking = True
                elif msg_type == "transcript":
                    if data.get("final"):
                        if data.get("role") == "user":
                            user_finals.append(str(data.get("text") or ""))
                        elif data.get("role") == "assistant":
                            assistant_final = str(data.get("text") or "")
                elif msg_type == "audio_end":
                    turn_id = _turn_id(data)
                    audio_ends.append(turn_id)
                    if turn_id == 0:
                        greeting_done.set()
                elif msg_type == "clear":
                    barge_clear_turn = _turn_id(data)
                    barge_cleared.set()
                elif msg_type == "metrics":
                    metrics_event = data
                elif msg_type == "tool":
                    if data.get("status") == "ok":
                        tools_ok.append(str(data.get("name") or ""))
                elif msg_type == "error":
                    error_events.append(str(data.get("message") or "unknown"))
            elif isinstance(message, bytes):
                turn_id, _frame_pcm = unpack_audio_frame(bytes(message))
                if turn_id == 1:
                    if first_turn1_mono is None:
                        first_turn1_mono = time.perf_counter()
                        if barge_mode and not barge_triggered:
                            barge_triggered = True
                            barge_task = asyncio.create_task(_barge_sender(ws))
                    turn1_frames += 1
                elif turn_id >= 2 and barge_mode:
                    barge_frames_ge_2 += 1

    async def _barge_sender(ws) -> None:
        await asyncio.sleep(BARGE_IN_DELAY_S)
        for block in chunk_bytes(barge_pcm, barge_frame_bytes):
            await ws.send(block)
            await asyncio.sleep(FRAME_MS / 1000.0)
        # Trailing silence lets the server VAD close the interrupting utterance
        # (without it the second transcript never finalizes).
        for block in chunk_bytes(
            silence(barge_fmt, TRAILING_SILENCE_MS), barge_frame_bytes
        ):
            await ws.send(block)
            await asyncio.sleep(FRAME_MS / 1000.0)

    async def wait_for_barge() -> None:
        deadline = time.monotonic() + PROBE_TIMEOUT_S
        while time.monotonic() < deadline:
            if barge_clear_turn is not None and barge_frames_ge_2 >= 1:
                return
            await asyncio.sleep(0.02)

    async def probe_normal() -> int:
        # The "checking" filler also emits audio_end(1), so audio_end alone is
        # not proof the answer finished. Wait for the metrics event instead.
        deadline = time.monotonic() + PROBE_TIMEOUT_S
        while time.monotonic() < deadline and metrics_event is None:
            await asyncio.sleep(0.02)
        e2e_ms = (
            float(metrics_event.get("e2e_ms"))
            if metrics_event is not None and metrics_event.get("e2e_ms") is not None
            else None
        )
        ok = (
            len(user_finals) > 0
            and any(text.strip() for text in user_finals)
            and saw_thinking
            and saw_speaking
            and turn1_frames >= 1
            and assistant_final is not None
            and assistant_final.strip() != ""
            and e2e_ms is not None
            and e2e_ms < E2E_LIMIT_MS
        )
        if not ok:
            if e2e_ms is None:
                print("PROBE FAIL missing_metrics_e2e_ms")
            elif e2e_ms >= E2E_LIMIT_MS:
                print(f"PROBE FAIL e2e_ms={e2e_ms}>=limit")
            else:
                print("PROBE FAIL assertions_failed")
            return 1
        if args.expect_tool and args.expect_tool not in tools_ok:
            print(f"PROBE FAIL missing_tool={args.expect_tool}")
            return 1
        suffix = f" tool={args.expect_tool}" if args.expect_tool else ""
        print(f"PROBE PASS e2e_ms={e2e_ms}{suffix}")
        return 0

    async with websockets.connect(
        args.url, additional_headers={"Origin": ORIGIN}
    ) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "start",
                    "sample_rate": 16000,
                    "encoding": "linear16",
                    "client_version": CLIENT_VERSION,
                }
            )
        )
        recv_task = asyncio.create_task(receive_loop(ws))

        try:
            while not greeting_done.is_set():
                await asyncio.sleep(0.02)
            for block in chunk_bytes(pcm, frame_bytes):
                if send_done.is_set():
                    break
                await ws.send(block)
                await asyncio.sleep(FRAME_MS / 1000.0)
            for block in chunk_bytes(silence(fmt, TRAILING_SILENCE_MS), frame_bytes):
                if send_done.is_set():
                    break
                await ws.send(block)
                await asyncio.sleep(FRAME_MS / 1000.0)
            send_done.set()

            if barge_mode:
                await wait_for_barge()
                barge_ok = barge_clear_turn is not None and barge_frames_ge_2 >= 1
                if not barge_ok:
                    print("PROBE FAIL barge_in_not_observed")
                    return 1
                print("PROBE PASS barge_in=true")
                return 0

            return await asyncio.wait_for(probe_normal(), timeout=PROBE_TIMEOUT_S)
        finally:
            for task in (recv_task, barge_task):
                if task is not None and not task.done():
                    task.cancel()
            tasks = [t for t in (recv_task, barge_task) if t is not None]
            await asyncio.gather(*tasks, return_exceptions=True)

    return 1


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (pct / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _read_latency_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            rows.append(data)
    return rows[-REPORT_TURNS:]


def _latency_log_path() -> Path:
    raw = os.environ.get("LATENCY_LOG_PATH")
    if not raw:
        try:
            from dotenv import dotenv_values

            raw = dotenv_values(".env").get("LATENCY_LOG_PATH")
        except Exception:  # noqa: BLE001 - .env is optional
            raw = None
    return Path(raw or "logs/latency.jsonl")


def _report() -> int:
    rows = _read_latency_rows(_latency_log_path())
    for field in REPORT_FIELDS:
        values = [
            float(row[field])
            for row in rows
            if isinstance(row.get(field), (int, float))
            and not isinstance(row.get(field), bool)
        ]
        if not values:
            print(f"LATENCY {field} p50=n/a p90=n/a n=0")
            continue
        print(
            f"LATENCY {field} p50={_percentile(values, 50):.1f} "
            f"p90={_percentile(values, 90):.1f} n={len(values)}"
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
        "error": getattr(exc, "code", "ws_probe_error"),
        "message": str(exc),
    }


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    if args.report:
        return _report()
    if not args.wav:
        print("PROBE FAIL missing_wav")
        return 1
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
