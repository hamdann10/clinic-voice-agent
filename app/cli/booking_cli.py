"""Booking CLI: `init-sheet`, `slots`, `book`, `callback` (SPEC §2.9).

Every subcommand prints JSON on stdout (except `init-sheet`, which prints
``SHEET_OK``) and exits 0 on success, 1 on a handled failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import traceback
from datetime import date, time
from zoneinfo import ZoneInfo

from app.booking.base import build_booking_store
from app.booking.models import (
    AvailabilityQuery,
    BookingRequest,
    BookingStoreError,
    BookingValidationError,
    CallbackRequest,
    SlotUnavailableError,
)
from app.clock import SystemClock
from app.config import ClinicConfig, ConfigError, load_clinic_config
from app.settings import Settings

DEFAULT_SESSION_ID = "cli"


def _print_json(payload: object) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _resolve_doctor(cfg: ClinicConfig, name: str):
    doctor = cfg.resolve_doctor(name)
    if doctor is None:
        raise BookingValidationError("unknown_doctor")
    return doctor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="booking_cli",
        description="Clinic booking store CLI (memory or Google).",
    )
    parser.add_argument(
        "--store",
        choices=("memory", "google"),
        default=None,
        help="override BOOKING_STORE from the environment",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "init-sheet",
        help="write the Sheet header rows if they are missing",
    )

    slots = subparsers.add_parser(
        "slots", help="print availability as JSON for one date"
    )
    slots.add_argument("--date", required=True, type=date.fromisoformat)
    slots.add_argument("--doctor", default=None, help="doctor name, id or alias")

    book = subparsers.add_parser("book", help="create a booking")
    book.add_argument("--name", required=True, help="patient name")
    book.add_argument("--phone", required=True, help="Indian mobile number")
    book.add_argument("--date", required=True, type=date.fromisoformat)
    book.add_argument("--time", required=True, type=time.fromisoformat)
    book.add_argument("--doctor", required=True, help="doctor name, id or alias")
    book.add_argument("--reason", default="")
    book.add_argument("--session-id", default=DEFAULT_SESSION_ID)

    callback = subparsers.add_parser("callback", help="log a callback request")
    callback.add_argument("--phone", required=True, help="Indian mobile number")
    callback.add_argument("--notes", default="")
    callback.add_argument("--session-id", default=DEFAULT_SESSION_ID)

    return parser


async def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    cfg = load_clinic_config(settings.clinic_config_path)
    clock = SystemClock(ZoneInfo(cfg.clinic.timezone))
    store = build_booking_store(settings, cfg, clock)

    try:
        if args.command == "init-sheet":
            ensure_headers = getattr(store, "ensure_sheet_headers", None)
            if ensure_headers is None:
                raise BookingValidationError("init_sheet_requires_google_store")
            await ensure_headers()
            print("SHEET_OK")
            return 0

        if args.command == "slots":
            doctor = None
            if args.doctor is not None:
                doctor = _resolve_doctor(cfg, args.doctor)
            result = await store.get_availability(
                AvailabilityQuery(
                    date=args.date,
                    doctor_id=doctor.id if doctor else None,
                )
            )
            _print_json(result.model_dump(mode="json"))
            return 0

        if args.command == "book":
            doctor = _resolve_doctor(cfg, args.doctor)
            result = await store.book(
                BookingRequest(
                    patient_name=args.name,
                    phone_number=args.phone,
                    date=args.date,
                    start=args.time,
                    doctor_id=doctor.id,
                    reason=args.reason,
                    session_id=args.session_id,
                )
            )
            _print_json(result.model_dump(mode="json"))
            return 0

        if args.command == "callback":
            result = await store.log_callback(
                CallbackRequest(
                    phone_number=args.phone,
                    notes=args.notes,
                    session_id=args.session_id,
                )
            )
            _print_json(result.model_dump(mode="json"))
            return 0

        raise BookingValidationError("unknown_command")
    finally:
        await store.aclose()


def _error_payload(exc: Exception) -> dict:
    payload: dict = {
        "ok": False,
        "error": getattr(exc, "code", "cli_error"),
        "message": str(exc),
    }
    if isinstance(exc, SlotUnavailableError):
        payload["alternatives"] = [
            slot.model_dump(mode="json") for slot in exc.alternatives
        ]
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = (
        Settings(booking_store=args.store) if args.store else Settings()
    )

    try:
        return asyncio.run(_dispatch(args, settings))
    except (BookingStoreError, ConfigError) as exc:
        _print_json(_error_payload(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        traceback.print_exc(file=sys.stderr)
        _print_json(_error_payload(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
