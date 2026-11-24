"""Text chat CLI over the receptionist brain (SPEC §2.9).

Interactive mode reads a user turn per line. ``--script`` feeds one user turn
per non-empty line and exits at EOF. Tool results are printed as
``TOOL <name> ok=<true|false> <compact json>``; each turn's spoken answer is
printed once as ``ASSISTANT: <text>``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

from app.booking.base import build_booking_store
from app.booking.models import BookingStoreError
from app.brain.llm import GroqLLMClient
from app.brain.receptionist import (
    BrainToolFinished,
    BrainTurnComplete,
    ConversationState,
    ReceptionistBrain,
)
from app.brain.tools import ToolExecutor
from app.clock import SystemClock
from app.config import ConfigError, load_clinic_config
from app.settings import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat_cli",
        description="Text REPL over the clinic receptionist brain.",
    )
    parser.add_argument(
        "--store",
        choices=("memory", "google"),
        default=None,
        help="override BOOKING_STORE from the environment",
    )
    parser.add_argument(
        "--script",
        default=None,
        help="read one user turn per non-empty line and exit at EOF",
    )
    return parser


async def _run_turn(
    brain: ReceptionistBrain,
    state: ConversationState,
    user_text: str,
) -> None:
    async for event in brain.respond(state, user_text):
        if isinstance(event, BrainToolFinished):
            ok = str(bool(event.result.get("ok"))).lower()
            payload = json.dumps(
                event.result, ensure_ascii=False, separators=(",", ":")
            )
            print(f"TOOL {event.name} ok={ok} {payload}")
        elif isinstance(event, BrainTurnComplete):
            if event.spoken_text:
                print(f"ASSISTANT: {event.spoken_text}")


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    cfg = load_clinic_config(settings.clinic_config_path)
    clock = SystemClock(ZoneInfo(cfg.clinic.timezone))
    store = build_booking_store(settings, cfg, clock)
    session_id = uuid.uuid4().hex[:12]
    tools = ToolExecutor(store, cfg, clock, session_id)
    brain = ReceptionistBrain(GroqLLMClient(settings), tools, cfg, clock)
    state = ConversationState(session_id=session_id)

    try:
        brain.start(state)
        print(f"ASSISTANT: {cfg.greeting_ml}")

        if args.script:
            script_path = Path(args.script)
            for line in script_path.read_text(encoding="utf-8").splitlines():
                user_text = line.strip()
                if not user_text:
                    continue
                await _run_turn(brain, state, user_text)
            return 0

        while True:
            try:
                user_text = input("YOU: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text:
                continue
            await _run_turn(brain, state, user_text)
        return 0
    finally:
        await store.aclose()


def _error_payload(exc: Exception) -> dict:
    return {
        "ok": False,
        "error": getattr(exc, "code", "cli_error"),
        "message": str(exc),
    }


def _ensure_utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - best effort on odd consoles
            pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdout()
    args = build_parser().parse_args(argv)
    settings = (
        Settings(booking_store=args.store) if args.store else Settings()
    )
    try:
        return asyncio.run(_run(args, settings))
    except (BookingStoreError, ConfigError) as exc:
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(_error_payload(exc), ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
